#!/usr/bin/env python3
"""Clean weak labels, synthesize training rows, and create group-safe splits."""
from __future__ import annotations

import ast
import json
import random
import re
from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit

SEED = 42
TASKS = ["image-classification", "object-detection", "semantic-segmentation", "text-classification", "named-entity-recognition", "text-generation", "time-series-forecasting", "recommender-system", "anomaly-detection", "regression"]
MODALITIES = ["images", "documents", "tabular data", "audio", "video", "sensor time series", "text", "user-item events"]
SIZE_TEXT = ["2,000 samples", "50,000 examples", "a few hundred rows", "around 10k records", "500 images", "1 million observations"]
COMPUTE = ["one small GPU", "a single CPU", "two GPUs", "Google Colab", "a modest cloud instance", "no accelerator"]
ISSUES = ["class imbalance", "rare cases", "rare positives", "missing values", "noisy labels", "small dataset", "outliers", "duplicate records", "high dimensionality", "domain shift", "no issue"]

BAD_REPO_WORDS = ("awesome", "paper", "benchmark", "dataset", "collection", "toolbox", "library", "framework", "template")
LEAK_RE = re.compile(r"\b(cross[_ -]?entropy|binary[_ -]?crossentropy|mse|mean squared error|bce|adamw?|sgd|accuracy|precision|recall|f1|auc|roc|iou|dice|rmse|mae|map)\b", re.I)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists(): return []
    with path.open("r", encoding="utf-8") as h:
        return [json.loads(line) for line in h if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as h:
        for row in rows:
            h.write(json.dumps(row, ensure_ascii=False) + "\n")


def clean_readme(text: str) -> str:
    text = re.sub(r"(?m)^\s*#{1,6}\s*(installation|install|usage|getting started|requirements|citation).*?(?=^#|\Z)", "", text, flags=re.I | re.S)
    text = re.sub(r"^\s*<[^>]+>.*?$", "", text, flags=re.M)
    text = re.sub(r"!?\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[!\[[^\]]*\]\([^)]*\)\]\([^)]*\)", "", text)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\bhttps?://\S+", " ", text)
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"\n+", "\n", text)
    sentences = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if LEAK_RE.search(sentence):
            continue
        sentence = re.sub(r"[#*_>`|]", " ", sentence)
        sentence = re.sub(r"\s+", " ", sentence).strip()
        if len(sentence.split()) >= 5:
            sentences.append(sentence)
    cleaned = " ".join(sentences)
    return " ".join(cleaned.split()[:200])


def ast_names(script: str) -> list[str]:
    """Extract only function names from AST Call nodes."""
    try:
        tree = ast.parse(script)
    except (SyntaxError, TypeError):
        return []
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            try:
                names.append(ast.unparse(node.func).lower())
            except Exception:
                continue
    return names


def exactly_one(values: set[str]) -> str | None:
    return next(iter(values)) if len(values) == 1 else None


def infer_labels(scripts: list[dict]) -> tuple[str | None, str | None, list[str] | None]:
    # Prefer executable entry/trainer scripts; ignore README strings and test utilities.
    preferred = [s for s in scripts if re.search(r"(?:^|/)(?:train[^/]*|main|trainer[^/]*)\.py$", s.get("path", ""), re.I)]
    candidates = preferred if preferred else scripts[:3]
    names: list[str] = []
    for script in candidates:
        names.extend(ast_names(script.get("text", "")))
    joined = "\n".join(names)

    losses: set[str] = set()
    loss_patterns = {
        "cross_entropy": r"(?:crossentropy(?:loss)?|cross_entropy(?:_loss)?|nll_loss)",
        "mse": r"(?:mse(?:loss)?|mean_squared_error)",
        "binary_cross_entropy": r"(?:bce(?:withlogits)?(?:loss)?|binary_cross_entropy(?:_with_logits)?)",
    }
    for label, pattern in loss_patterns.items():
        if re.search(r"(?<![A-Za-z0-Z0-9_])" + pattern + r"(?![A-Za-z0-9_])", joined, re.I):
            losses.add(label)
    loss = exactly_one(losses)

    optimizers: set[str] = set()
    for label, pattern in (("adamw", r"adamw"), ("adam", r"adam"), ("sgd", r"sgd")):
        if re.search(r"(?<![A-Za-z0-9_])" + pattern + r"(?![A-Za-z0-9_])", joined, re.I):
            optimizers.add(label)
    optimizer = exactly_one(optimizers)

    metric_patterns = {
        "accuracy": r"accuracy(?:_score)?",
        "precision_recall_f1": r"(?:precision(?:_score)?|recall(?:_score)?|f1(?:_score)?)",
        "auc_roc": r"(?:auc|roc_auc(?:_score)?|auc_score)",
        "rmse_mae": r"(?:rmse|mae|mean_absolute_error)",
        "iou_dice": r"(?:iou|dice(?:_score)?|jaccard(?:_score)?)",
        "map": r"(?<![A-Za-z0-9_])(?:map|average_precision)(?![A-Za-z0-9_])",
    }
    metrics = sorted({label for label, pattern in metric_patterns.items()
                      if re.search(r"(?<![A-Za-z0-9_])" + pattern + r"(?![A-Za-z0-9_])", joined, re.I)})
    return loss, optimizer, metrics or None


def align_entities(text: str) -> list[str]:
    words = text.split()
    tags: list[str] = []
    previous_entity: str | None = None
    task_phrases = ("semantic-segmentation", "image-classification", "object-detection", "text-classification", "named-entity-recognition", "text-generation", "time-series-forecasting", "recommender-system", "anomaly-detection", "regression")
    modality_words = {"image", "images", "x-ray", "x-rays", "document", "documents", "text", "tabular", "audio", "video", "sensor", "user-item", "satellite", "mri"}
    task_words = {"classify", "classification", "detect", "detection", "segment", "segmentation", "extract", "generate", "forecast", "recommend", "recommendation", "anomaly", "predict", "regression", "tag", "label"}
    issue_words = {"imbalance", "missing", "noisy", "outliers", "duplicates", "rare", "shift", "sparse", "imbalanced"}
    compute_words = {"gpu", "gpus", "cpu", "colab", "accelerator", "cloud"}
    for word in words:
        low = word.lower().rstrip(".,;:!?()")
        entity: str | None = None
        if low in task_phrases or low in task_words:
            entity = "TASK"
        elif low in modality_words:
            entity = "MODALITY"
        elif re.search(r"\d", low):
            entity = "DATA_SIZE"
        elif low in compute_words:
            entity = "COMPUTE"
        elif low in issue_words:
            entity = "DATA_ISSUE"
        if entity is None:
            tags.append("O")
            previous_entity = None
        else:
            tags.append("B-" + entity if previous_entity != entity else "I-" + entity)
            previous_entity = entity
    return tags


def synthetic_rows(count: int = 600) -> list[dict]:
    rng = random.Random(SEED)
    templates = [
        "I need to spot {item} in {modality}; {size} are available on {compute}, with {issue}.",
        "We're building a system that decides whether {item} is present in {modality}; we have {size} and {compute}, plus {issue}.",
        "Can you help me identify {item} from {modality}? The dataset contains {size}, I use {compute}, and face {issue}.",
        "My team wants to draw boxes around {item} inside {modality}, with {size} examples, {compute}, and {issue}.",
        "I am outlining the pixels belonging to {item} in {modality}; resources are {compute}, size is {size}, and the main issue is {issue}.",
        "How should I organize a document sorter for {item} using {modality}? I have {size}, run on {compute}, and deal with {issue}.",
        "Please design a way to find names and organizations in {modality}; my corpus has {size}, uses {compute}, and has {issue}.",
        "I want to write {item} automatically from {modality}, backed by {size} examples on {compute}, despite {issue}.",
        "Help forecast {item} from {modality}; records include {size}, hardware is {compute}, and data has {issue}.",
        "Which {item} should be suggested to users based on {modality}? We have {size}, use {compute}, and face {issue}.",
        "I need to flag unusual {item} readings from {modality}; the set is {size}, infrastructure is {compute}, and we see {issue}.",
        "Estimate {item} numerically from {modality}; training data is {size}, resources are {compute}, and the problem includes {issue}.",
        "Our project must tell customers which {item} will happen next using {modality}, {size}, {compute}, and {issue}.",
        "Can we rank {item} candidates from {modality} for a prototype with {size}, using {compute} and handling {issue}?",
        "We are creating a medical triage assistant to recognize {item} in {modality}; data={size}, hardware={compute}, caveat={issue}.",
        "The goal is to isolate every region showing {item} in {modality}; {size} are labeled, {compute} is available, and {issue} remains.",
        "I would like to summarize {item} from {modality}, train with {size}, deploy on {compute}, and address {issue}.",
        "A model should map {modality} to {item} on {compute}; our collection has {size} and is affected by {issue}.",
        "We need to screen {modality} for {item}; budgeted compute is {compute}, sample size is {size}, and constraints include {issue}.",
        "Design an analytics pipeline that predicts {item} from {modality}, given {size}, {compute}, and {issue}.",
    ]
    pairs = [
        ("image-classification", "disease", "chest X-rays"),
        ("object-detection", "vehicles", "dashboard-camera frames"),
        ("semantic-segmentation", "road regions", "satellite imagery"),
        ("text-classification", "support categories", "customer messages"),
        ("named-entity-recognition", "organizations and people", "legal documents"),
        ("text-generation", "product descriptions", "catalog attributes"),
        ("time-series-forecasting", "weekly demand", "store sales history"),
        ("recommender-system", "movies", "user-item interactions"),
        ("anomaly-detection", "fraud", "transaction records"),
        ("regression", "delivery duration", "trip data"),
    ]
    rows: list[dict] = []
    seen: set[str] = set()
    for i in range(count * 3):
        task, item, modality = rng.choice(pairs)
        size = rng.choice(SIZE_TEXT)
        compute = rng.choice(COMPUTE)
        issue = rng.choice(ISSUES)
        template_id = f"template-{i % 20:02d}"
        text = rng.choice(templates).format(item=item, modality=modality, size=size, compute=compute, issue=issue)
        if text in seen:
            continue
        seen.add(text)
        if issue in {"class imbalance", "rare cases", "rare positives", "imbalanced"}:
            loss, metrics = "cross_entropy", ["precision_recall_f1", "auc_roc"]
        elif task in {"object-detection"}:
            loss, metrics = "cross_entropy", ["map"]
        elif task == "semantic-segmentation":
            loss, metrics = "cross_entropy", ["iou_dice"]
        elif task in {"regression", "time-series-forecasting"}:
            loss, metrics = "mse", ["rmse_mae"]
        elif issue == "outliers":
            loss, metrics = "mse", ["rmse_mae"]
        else:
            loss, metrics = "cross_entropy", ["accuracy"]
        optimizer = "adamw" if compute not in {"a single CPU", "no accelerator"} else "sgd"
        if issue in {"small dataset", "domain shift"}:
            optimizer = "adamw"
        rows.append({"text": text, "task_type": task, "loss": loss, "optimizer": optimizer,
                     "metrics": metrics, "entity_tags": align_entities(text), "source": "synthetic",
                     "repo": None, "group": template_id, "template_id": template_id})
        if len(rows) == count:
            break
    return rows


def merge_small_classes(rows: list[dict]) -> None:
    for key in ("task_type", "loss", "optimizer"):
        counts: dict[str, int] = {}
        for row in rows:
            value = row.get(key)
            if value is not None: counts[value] = counts.get(value, 0) + 1
        for row in rows:
            value = row.get(key)
            if value is not None and counts[value] < 15:
                row[key] = "other"
    metric_counts: dict[str, int] = {}
    for row in rows:
        for metric in row.get("metrics") or []:
            metric_counts[metric] = metric_counts.get(metric, 0) + 1
    for row in rows:
        if row.get("metrics") is not None:
            row["metrics"] = ["other" if metric_counts[m] < 15 else m for m in row["metrics"]]
            row["metrics"] = sorted(set(row["metrics"]))


def main() -> None:
    data_dir = Path("data"); data_dir.mkdir(exist_ok=True)
    raw_rows = read_jsonl(data_dir / "raw/repos.jsonl")
    real: list[dict] = []
    seen: set[str] = set()
    for repo in raw_rows:
        text = clean_readme(repo.get("readme", ""))
        name = repo.get("repo", "unknown")
        if len(text.split()) < 30 or len(text.split()) > 1500:
            continue
        if any(w in name.lower() for w in BAD_REPO_WORDS):
            continue
        if text in seen:
            continue
        seen.add(text)
        loss, optimizer, metrics = infer_labels(repo.get("scripts", []))
        real.append({"text": text, "task_type": repo["topic"], "loss": loss,
                     "optimizer": optimizer, "metrics": metrics,
                     "entity_tags": align_entities(text), "source": "real", "repo": name,
                     "group": name, "template_id": None})
    merge_small_classes(real + synthetic_rows(600))

    synthetic = synthetic_rows(600)
    merge_small_classes(real + synthetic)
    real_trainval: list[dict] = []
    test_real: list[dict] = []
    if real:
        names = sorted({r["repo"] for r in real})
        gss_test = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
        trainval_idx, test_idx = next(gss_test.split(real, groups=[r["repo"] for r in real]))
        test_real = [real[i] for i in test_idx]
        real_trainval = [real[i] for i in trainval_idx]

    train_real: list[dict] = []; val_real: list[dict] = []
    if real_trainval:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.1764705882, random_state=SEED)
        tr, va = next(gss.split(real_trainval, groups=[r["repo"] for r in real_trainval]))
        train_real = [real_trainval[i] for i in tr]; val_real = [real_trainval[i] for i in va]

    syn_train: list[dict] = []; syn_val: list[dict] = []
    gss_syn = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    st, sv = next(gss_syn.split(synthetic, groups=[r["group"] for r in synthetic]))
    syn_train = [synthetic[i] for i in st]; syn_val = [synthetic[i] for i in sv]

    train = train_real + syn_train; val = val_real + syn_val

    # 30 hand-written realistic descriptions: template is copied here when absent.
    test_template = data_dir / "test_user_style.jsonl"
    if not test_template.exists():
        user_descriptions = [
            "I have 2,000 chest X-ray images and pneumonia is rare; build a one-GPU design.",
            "Classify customer support tickets with 50,000 texts on a small CPU server.",
            "Detect cars and pedestrians in 10k dashboard-camera frames using one GPU.",
            "Segment tumors in 500 MRI slices; the dataset is small and labels are noisy.",
            "Extract organizations and people from legal documents for an academic prototype.",
            "Generate short product descriptions from tabular attributes with Colab.",
            "Forecast daily retail demand from 1 million sensor observations.",
            "Recommend movies to users with 50,000 interactions and a modest cloud instance.",
            "Find unusual machine readings in a 20k-row sensor dataset with missing values.",
            "Predict house prices from 3,000 listings using a single CPU.",
            "Build a binary image classifier with 800 skin-lesion photos and severe imbalance.",
            "Classify 15k news articles on one small GPU; categories have duplicate records.",
            "Create bounding boxes for 4,500 warehouse items with limited GPU memory.",
            "Segment satellite imagery, 12k patches, on two GPUs, where classes are rare.",
            "Tag symptoms and medications in clinical notes; 8k documents and a CPU only.",
            "Write summaries for support chats; a 7B model is unavailable, use Colab.",
            "Predict hourly energy use for 5k days with outliers and no accelerator.",
            "Build an e-commerce recommender from sparse user-item events on one GPU.",
            "Detect fraud anomalies in 100k transactions with highly imbalanced classes.",
            "Estimate delivery duration from 25k tabular trips on a modest server.",
            "Classify plant leaves from 1,200 images despite domain shift.",
            "Detect sarcasm in 30k tweets with noisy labels and two GPUs.",
            "Localize defects in PCB images using 900 samples and a single GPU.",
            "Separate road, vehicles, and people in urban video frames with 6k annotations.",
            "Extract named entities from 10k social posts in a single-CPU environment.",
            "Generate SQL queries from text using 40k examples and one GPU.",
            "Forecast store traffic with 2k weekly observations and missing values.",
            "Rank articles for each reader using 200k interactions and high dimensionality.",
            "Flag unusual credit-card activity where positive cases are rare.",
            "Predict student exam scores from 6k rows with noisy measurements.",
        ]
        write_jsonl(test_template, [{"text": text, "task_type": None, "loss": None,
                                     "optimizer": None, "metrics": None, "entity_tags": None,
                                     "source": "test_user_style", "repo": None,
                                     "labels": None} for text in user_descriptions])

    root_benchmark = Path("test_user_style.jsonl")
    if root_benchmark.exists():
        labeled = read_jsonl(root_benchmark)
        for row in labeled:
            row["source"] = "test_user_style"
            row["repo"] = None
            row["entity_tags"] = align_entities(row["text"])
        write_jsonl(data_dir / "test_user_style.jsonl", labeled)

    write_jsonl(data_dir / "train.jsonl", train)
    write_jsonl(data_dir / "val.jsonl", val)
    write_jsonl(data_dir / "test.jsonl", test_real)

    for split, rows in [("train", train), ("val", val), ("test", test_real)]:
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["task_type"]] = counts.get(r["task_type"], 0) + 1
        print(split, len(rows), counts)


if __name__ == "__main__":
    main()
