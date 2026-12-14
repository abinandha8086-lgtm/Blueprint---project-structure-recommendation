#!/usr/bin/env python3
"""Deterministic retrieval and starter-scaffold generation for Blueprint."""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Iterable

import chromadb
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

MODEL_DIR = Path("models/blueprint")
RAG_DIR = Path("rag_store")
COLLECTION_NAME = "blueprint_sources"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def make_vectorizer() -> HashingVectorizer:
    return HashingVectorizer(n_features=2048, alternate_sign=False, norm="l2", ngram_range=(1, 2))


def corpus_documents() -> list[dict]:
    """Build source-grounded documents from collected repositories and split rows."""
    docs: list[dict] = []

    for repo in read_jsonl(Path("data/raw/repos.jsonl")):
        repo_name = repo.get("repo") or "unknown"
        readme = repo.get("readme") or ""
        scripts = repo.get("scripts") or []
        text = "\n".join(filter(None, [repo_name, repo.get("topic", ""), readme, *[s.get("text", "")[:3000] for s in scripts]]))
        if len(text.strip()) < 30:
            continue
        scripts_text = " ".join(s.get("path", "") for s in scripts)
        docs.append({
            "id": "repo:" + repo_name,
            "text": text[:12000],
            "metadata": {
                "source_type": "public_repository",
                "title": repo_name,
                "url": f"https://github.com/{repo_name}" if repo_name != "unknown" else "",
                "topic": repo.get("topic", ""),
                "license": repo.get("license", ""),
                "scripts": scripts_text,
            },
        })

    for split in ("train", "val", "test"):
        for index, row in enumerate(read_jsonl(Path(f"data/{split}.jsonl"))):
            if row.get("source") != "synthetic":
                continue
            text = f"{row['text']} task={row.get('task_type')} loss={row.get('loss')} optimizer={row.get('optimizer')} metrics={','.join(row.get('metrics') or [])}"
            docs.append({
                "id": f"synthetic:{split}:{index}",
                "text": text,
                "metadata": {
                    "source_type": "synthetic_rule",
                    "title": f"Blueprint synthetic rule row {index}",
                    "url": "",
                    "topic": row.get("task_type", ""),
                    "loss": row.get("loss", ""),
                    "optimizer": row.get("optimizer", ""),
                },
            })

    return docs


def build_index(force: bool = False) -> dict:
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    vectorizer_path = RAG_DIR / "vectorizer.pkl"

    client = chromadb.PersistentClient(path=str(RAG_DIR / "chroma"))
    if force:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    collection = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    docs = corpus_documents()
    vectorizer = make_vectorizer()
    embeddings = vectorizer.transform([d["text"] for d in docs]).astype(np.float32)

    if docs:
        collection.upsert(
            ids=[d["id"] for d in docs],
            embeddings=embeddings.toarray().tolist(),
            documents=[d["text"] for d in docs],
            metadatas=[d["metadata"] for d in docs],
        )
    vectorizer_path.write_bytes(pickle.dumps(vectorizer))
    return {"documents": len(docs), "collection": COLLECTION_NAME}


class BlueprintRetriever:
    def __init__(self) -> None:
        vectorizer_path = RAG_DIR / "vectorizer.pkl"
        if not vectorizer_path.exists():
            build_index()
        self.vectorizer = pickle.loads(vectorizer_path.read_bytes())
        client = chromadb.PersistentClient(path=str(RAG_DIR / "chroma"))
        self.collection = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    def retrieve(self, query: str, k: int = 5) -> list[dict]:
        if self.collection.count() == 0:
            return []
        embedding = self.vectorizer.transform([query]).astype(np.float32).toarray()[0].tolist()
        result = self.collection.query(query_embeddings=[embedding], n_results=min(k, self.collection.count()))
        hits = []
        for doc, metadata, distance, doc_id in zip(
            result.get("documents", [[]])[0],
            result.get("metadatas", [[]])[0],
            result.get("distances", [[]])[0],
            result.get("ids", [[]])[0],
        ):
            hits.append({
                "id": doc_id,
                "text": doc[:500],
                "metadata": metadata,
                "distance": round(float(distance), 6),
            })
        return hits


def infer_framework(text: str, task: str) -> str:
    low = text.lower()
    if task in {"text-classification", "named-entity-recognition", "text-generation"}:
        return "Hugging Face Transformers (DistilBERT/BERT)"
    if task in {"object-detection", "semantic-segmentation", "image-classification"}:
        return "PyTorch + torchvision"
    if task in {"recommender-system", "regression", "time-series-forecasting", "anomaly-detection"}:
        return "PyTorch"
    if re.search(r"\b(tabular|table|csv|rows|pandas)\b", low):
        return "scikit-learn + pandas"
    return "PyTorch"


def recommendation_from_prediction(text: str, prediction: dict, hits: list[dict]) -> dict:
    task = prediction["task_type"]["value"]
    loss = prediction["loss"]["value"]
    optimizer = prediction["optimizer"]["value"]
    metrics = [m["value"] for m in prediction["metrics"] if m["value"] != "uncertain"]

    framework = infer_framework(text, task)
    citations = []
    seen = set()
    for hit in hits:
        meta = hit["metadata"]
        url = meta.get("url")
        label = meta.get("title") or meta.get("source_type") or "source"
        key = url or label
        if key in seen:
            continue
        seen.add(key)
        citations.append({"title": label, "url": url or None, "source_type": meta.get("source_type")})

    evidence = " ".join(f"[{i + 1}] {c['title']}" for i, c in enumerate(citations))
    explanation = (
        f"For the predicted {task} task, use {loss} and {optimizer}. "
        f"Evaluate with {', '.join(metrics) if metrics else 'task-appropriate metrics'}. "
        f"The recommendation is grounded by retrieved project patterns: {evidence or 'no indexed citations'}."
    )
    return {
        "framework": framework,
        "rationale": explanation,
        "citations": citations,
        "retrieved_sources": hits,
    }


def starter_scaffold(prediction: dict, rag: dict) -> str:
    task = prediction["task_type"]["value"]
    loss = prediction["loss"]["value"]
    optimizer = prediction["optimizer"]["value"]
    metrics = [m["value"] for m in prediction["metrics"] if m["value"] != "uncertain"]

    loss_code = {
        "mse": "nn.MSELoss()",
        "cross_entropy": "nn.CrossEntropyLoss()",
    }.get(loss, "nn.CrossEntropyLoss()")
    optimizer_code = {
        "adam": "torch.optim.Adam(model.parameters(), lr=1e-3)",
        "adamw": "torch.optim.AdamW(model.parameters(), lr=3e-4)",
        "sgd": "torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)",
    }.get(optimizer, "torch.optim.AdamW(model.parameters(), lr=3e-4)")

    return f'''"""Generated Blueprint starter scaffold. Replace the TODO data/label/model sections."""
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


TASK = {task!r}
LOSS_NAME = {loss!r}
OPTIMIZER_NAME = {optimizer!r}
METRICS = {metrics!r}
FRAMEWORK = {rag["framework"]!r}


class ProjectDataset(Dataset):
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        # TODO: load your images/text/tabular records and labels.
        self.samples = []

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        raise NotImplementedError("Load one (features, label) sample here.")


def build_model():
    # TODO: replace with the architecture appropriate for TASK.
    return nn.Linear(1, 1)


def main():
    model = build_model()
    criterion = {loss_code}
    optimizer = {optimizer_code}
    print({{"task": TASK, "loss": LOSS_NAME, "optimizer": OPTIMIZER_NAME,
            "metrics": METRICS, "framework": FRAMEWORK}})
    print("Generated scaffold is ready; implement ProjectDataset and build_model with your data.")


if __name__ == "__main__":
    main()
'''


def write_starter_scaffold(prediction: dict, rag: dict, output_path: Path | None = None) -> Path:
    output_path = output_path or Path("generated/starter.py")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(starter_scaffold(prediction, rag), encoding="utf-8")
    return output_path
