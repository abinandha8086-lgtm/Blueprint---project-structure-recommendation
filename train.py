#!/usr/bin/env/python3
#!/usr/bin/env python3
"""Train the shared-encoder Blueprint model over 3 fixed seeds."""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer
from transformers import get_linear_schedule_with_warmup

from model import BlueprintModel, MODEL_NAME

SEEDS = [42, 43, 44]


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


class BlueprintDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer, maps: dict):
        self.rows = rows; self.tokenizer = tokenizer; self.maps = maps

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        words = row["text"].split()
        encoding = self.tokenizer(words, is_split_into_words=True, truncation=True, max_length=256,
                                  padding="max_length", return_tensors="pt", return_offsets_mapping=True)
        offsets = encoding.pop("offset_mapping")
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        item["task"] = torch.tensor(self.maps["task_to_id"].get(row["task_type"]), dtype=torch.long)
        item["loss"] = torch.tensor(self.maps["loss_to_id"].get(row["loss"]), dtype=torch.long) if row["loss"] is not None else torch.tensor(-100)
        item["optimizer"] = torch.tensor(self.maps["optimizer_to_id"].get(row["optimizer"]), dtype=torch.long) if row["optimizer"] is not None else torch.tensor(-100)
        metric_vector = torch.zeros(len(self.maps["metric_labels"]), dtype=torch.float)
        metric_mask = torch.tensor(1.0)
        if row.get("metrics"):
            for label in row["metrics"]:
                if label in self.maps["metric_to_id"]: metric_vector[self.maps["metric_to_id"][label]] = 1.0
        else:
            metric_mask = torch.tensor(0.0)
        item["metric"] = metric_vector
        item["metric_mask"] = metric_mask
        tags = row.get("entity_tags")
        entity_ids = torch.full_like(item["input_ids"], -100)
        entity_mask = torch.zeros_like(item["input_ids"], dtype=torch.float)
        if tags:
            word_ids = encoding.word_ids(batch_index=0)
            previous_word = None
            for pos, word_id in enumerate(word_ids):
                if word_id is None or word_id == previous_word:
                    continue
                previous_word = word_id
                if word_id < len(tags):
                    entity_ids[pos] = self.maps["entity_to_id"].get(tags[word_id], self.maps["entity_to_id"]["O"])
                    entity_mask[pos] = 1.0
        item["entity"] = entity_ids
        item["entity_mask"] = entity_mask
        return item


def masked_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    mask = target.ne(-100)
    if not mask.any(): return logits.sum() * 0.0
    return nn.functional.cross_entropy(logits[mask], target[mask], weight=weight)


def macro_f1(pred: list[int], truth: list[int], num_classes: int) -> float:
    from sklearn.metrics import f1_score
    truth_np, pred_np = np.array(truth), np.array(pred)
    return float(f1_score(truth_np, pred_np, average="macro", labels=list(range(num_classes)), zero_division=0))


def build_maps(rows: list[dict]) -> dict:
    def labels(kind: str, synthetic_fallback: list[str]) -> list[str]:
        found = sorted({r[kind] for r in rows if r.get(kind) is not None})
        return found if found else synthetic_fallback
    task_labels = labels("task_type", [])
    loss_labels = sorted({r["loss"] for r in rows if r.get("loss") is not None} | {"other"})
    optimizer_labels = sorted({r["optimizer"] for r in rows if r.get("optimizer") is not None} | {"other"})
    metric_labels = sorted({
        metric
        for row in rows
        for metric in (row.get("metrics") or [])
    })
    if "other" not in metric_labels: metric_labels.append("other")
    entity_labels = ["O", "B-TASK", "I-TASK", "B-MODALITY", "I-MODALITY", "B-DATA_SIZE", "I-DATA_SIZE", "B-COMPUTE", "I-COMPUTE", "B-DATA_ISSUE", "I-DATA_ISSUE"]
    def mapping(values: list[str]) -> dict[str, int]: return {v: i for i, v in enumerate(values)}
    return {"task_labels": task_labels, "task_to_id": mapping(task_labels), "loss_labels": loss_labels, "loss_to_id": mapping(loss_labels), "optimizer_labels": optimizer_labels, "optimizer_to_id": mapping(optimizer_labels), "metric_labels": metric_labels, "metric_to_id": mapping(metric_labels), "entity_labels": entity_labels, "entity_to_id": mapping(entity_labels)}


def inverse_frequency_weights(rows: list[dict], kind: str, labels: list[str], id_map: dict[str, int]) -> torch.Tensor:
    counts = np.ones(len(labels), dtype=np.float32)
    for row in rows:
        value = row.get(kind)
        if value in id_map:
            counts[id_map[value]] += 1.0
    weights = counts.sum() / (counts * len(labels))
    return torch.tensor(weights, dtype=torch.float32)


def train() -> None:
    train_rows = read_jsonl("data/train.jsonl")
    val_rows = read_jsonl("data/val.jsonl")
    real_val_rows = [row for row in val_rows if row.get("source") == "real"]
    maps = build_maps(train_rows + val_rows)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_set = BlueprintDataset(train_rows, tokenizer, maps)
    val_set = BlueprintDataset(real_val_rows, tokenizer, maps) if real_val_rows else BlueprintDataset(val_rows, tokenizer, maps)
    train_loader = DataLoader(train_set, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=16)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_states: dict[int, dict] = {}
    seed_scores: dict[str, float] = {}

    for seed in SEEDS:
        set_seed(seed)
        model = BlueprintModel(
            len(maps["task_labels"]), len(maps["loss_labels"]), len(maps["optimizer_labels"]),
            len(maps["metric_labels"]), len(maps["entity_labels"]),
        ).to(device)
        model.register_buffer("task_weight", inverse_frequency_weights(train_rows, "task_type", maps["task_labels"], maps["task_to_id"]).to(device))
        model.register_buffer("loss_weight", inverse_frequency_weights(train_rows, "loss", maps["loss_labels"], maps["loss_to_id"]).to(device))
        model.register_buffer("optimizer_weight", inverse_frequency_weights(train_rows, "optimizer", maps["optimizer_labels"], maps["optimizer_to_id"]).to(device))

        optimizer = AdamW(model.parameters(), lr=3e-5)
        warmup_steps = max(1, len(train_loader) // 10)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps,
            num_training_steps=max(1, len(train_loader) * 8),
        )
        patience = 2
        seed_best = -1.0
        seed_state = None

        for epoch in range(8):
            model.train()
            for batch in train_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                optimizer.zero_grad()
                result = model(**batch)
                result["loss"].backward()
                optimizer.step()
                scheduler.step()

            model.eval()
            task_true, task_pred = [], []
            loss_true, loss_pred = [], []
            opt_true, opt_pred = [], []
            with torch.no_grad():
                for batch in val_loader:
                    batch_cpu = {key: value for key, value in batch.items()}
                    batch = {key: value.to(device) for key, value in batch.items()}
                    logits = model(**batch)["logits"]
                    task_pred += logits[0].argmax(-1).cpu().tolist()
                    task_true += batch_cpu["task"].tolist()
                    loss_mask = batch_cpu["loss"].ne(-100)
                    loss_pred += logits[1].argmax(-1)[loss_mask].cpu().tolist()
                    loss_true += batch_cpu["loss"][loss_mask].tolist()
                    opt_mask = batch_cpu["optimizer"].ne(-100)
                    opt_pred += logits[2].argmax(-1)[opt_mask].cpu().tolist()
                    opt_true += batch_cpu["optimizer"][opt_mask].tolist()

            scores = [macro_f1(task_pred, task_true, len(maps["task_labels"]))]
            if loss_true:
                scores.append(macro_f1(loss_pred, loss_true, len(maps["loss_labels"])))
            if opt_true:
                scores.append(macro_f1(opt_pred, opt_true, len(maps["optimizer_labels"])))
            score = float(np.mean(scores))
            print(f"seed={seed} epoch={epoch + 1} real_val_macro_f1={score:.4f}")

            if score > seed_best:
                seed_best = score
                seed_state = copy.deepcopy(model.state_dict())
                patience = 2
            else:
                patience -= 1
                if patience <= 0:
                    print("Early stopping")
                    break

        seed_states[seed] = seed_state
        seed_scores[str(seed)] = seed_best

    best_seed = max(SEEDS, key=lambda seed: seed_scores[str(seed)])
    output = Path("models/blueprint")
    output.mkdir(parents=True, exist_ok=True)
    torch.save(seed_states[best_seed], output / "pytorch_model.bin")
    with (output / "label_maps.json").open("w", encoding="utf-8") as handle:
        json.dump(maps, handle, indent=2)
    with (output / "training.json").open("w", encoding="utf-8") as handle:
        json.dump({
            "model_name": MODEL_NAME,
            "best_seed": best_seed,
            "best_val_macro_f1": seed_scores[str(best_seed)],
            "seeds": SEEDS,
            "seed_real_val_scores": seed_scores,
        }, handle, indent=2)


if __name__ == "__main__":
    train()
