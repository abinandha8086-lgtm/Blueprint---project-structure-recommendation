#!/usr/bin/env python3
"""Predict Blueprint design decisions and entities for one description."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from model import BlueprintModel, MODEL_NAME
from rag import BlueprintRetriever, recommendation_from_prediction, write_starter_scaffold

def uncertain(value: str, confidence: float) -> str:
    return value if confidence >= 0.5 else "uncertain"


def uncertain_threshold(value: str, confidence: float, threshold: float) -> str:
    return value if confidence >= threshold else "uncertain"


def main() -> None:
    args = sys.argv[1:]
    no_rag = "--no-rag" in args
    args = [arg for arg in args if arg != "--no-rag"]
    write_scaffold = "--scaffold" in args
    args = [arg for arg in args if arg != "--scaffold"]

    if not args:
        text = input("Enter a plain-English ML project description: ").strip()
        if not text:
            print("Description cannot be empty.")
            raise SystemExit(2)
    else:
        text = " ".join(args)
    model_dir = Path("models/blueprint")
    maps = json.loads((model_dir / "label_maps.json").read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BlueprintModel(
        len(maps["task_labels"]), len(maps["loss_labels"]), len(maps["optimizer_labels"]),
        len(maps["metric_labels"]), len(maps["entity_labels"]),
    )
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    words = text.split()
    encoded = tokenizer(words, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        output = model(**{k: v for k, v in encoded.items() if k in {"input_ids", "attention_mask", "token_type_ids"}})
        task, loss, optimizer, metrics, entities = output["logits"]

    task_probs = task.softmax(-1).squeeze(0)
    loss_probs = loss.softmax(-1).squeeze(0)
    opt_probs = optimizer.softmax(-1).squeeze(0)
    metric_probs = metrics.sigmoid().squeeze(0)

    def best(probs: torch.Tensor, labels: list[str]) -> tuple[str, float]:
        i = int(probs.argmax())
        return labels[i], float(probs[i])

    task_threshold = max(0.35, 1.0 / len(maps["task_labels"]))
    loss_threshold = 0.60
    optimizer_threshold = 0.60
    task_value, task_conf = best(task_probs, maps["task_labels"])
    loss_value, loss_conf = best(loss_probs, maps["loss_labels"])
    opt_value, opt_conf = best(opt_probs, maps["optimizer_labels"])
    metric_values = [(label, float(metric_probs[i])) for i, label in enumerate(maps["metric_labels"])
                     if float(metric_probs[i]) >= 0.5]

    entity_ids = entities.argmax(-1).squeeze(0).tolist()
    word_ids = encoded.word_ids(batch_index=0)
    entities_out: dict[str, list[str]] = {}
    previous_word_id: int | None = None
    current_entity: str | None = None
    pieces: list[str] = []

    def flush_entity() -> None:
        if current_entity and pieces:
            entities_out.setdefault(current_entity, []).append(" ".join(pieces))

    for position, word_id in enumerate(word_ids):
        if word_id is None or word_id == previous_word_id:
            continue
        previous_word_id = word_id
        if word_id >= len(words) or position >= len(entity_ids):
            continue
        tag = maps["entity_labels"][entity_ids[position]]
        entity = None if tag == "O" else tag.split("-")[-1]
        if entity is None:
            flush_entity()
            pieces = []
            current_entity = None
        elif entity == current_entity:
            pieces.append(words[word_id])
        else:
            flush_entity()
            pieces = [words[word_id]]
            current_entity = entity
    flush_entity()

    result = {
        "task_type": {"value": uncertain_threshold(task_value, task_conf, task_threshold), "confidence": round(task_conf, 4)},
        "loss": {"value": uncertain_threshold(loss_value, loss_conf, loss_threshold), "confidence": round(loss_conf, 4)},
        "optimizer": {"value": uncertain_threshold(opt_value, opt_conf, optimizer_threshold), "confidence": round(opt_conf, 4)},
        "metrics": [{"value": uncertain_threshold(label, conf, 0.5), "confidence": round(conf, 4)} for label, conf in metric_values],
        "entities": entities_out,
    }
    if not no_rag:
        rag = recommendation_from_prediction(text, result, BlueprintRetriever().retrieve(text, k=5))
        result["recommendation"] = rag
        if write_scaffold:
            scaffold_path = write_starter_scaffold(result, rag)
            result["starter_scaffold"] = str(scaffold_path)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
