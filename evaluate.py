#!/usr/bin/env python3
"""Evaluate Blueprint and baseline classifiers on the test split."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from transformers import AutoTokenizer

from model import BlueprintModel, MODEL_NAME

SEED = 42


def read_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as h:
        return [json.loads(line) for line in h if line.strip()]


def decision_metrics(y_true: list, y_pred: list) -> dict:
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}


def assert_no_group_overlap(train: list[dict], val: list[dict], test: list[dict]) -> None:
    groups = lambda rows: {r.get("group") for r in rows if r.get("group") is not None}
    synthetic = lambda rows: {r.get("group") for r in rows if r.get("source") == "synthetic"}
    assert groups(train).isdisjoint(groups(val))
    assert groups(train).isdisjoint(groups(test))
    assert groups(val).isdisjoint(groups(test))
    assert not synthetic(test)


def majority_predictions(truth: list[str], train_values: list[str]) -> list[str]:
    values = [v for v in train_values if v is not None]
    majority = max(set(values), key=values.count) if values else "other"
    return [majority for _ in truth]


def majority_per_task(train: list[dict], test: list[dict], key: str) -> list[str]:
    mapping: dict[str, str] = {}
    for task in sorted({r["task_type"] for r in train if r.get("task_type") is not None}):
        values = [r[key] for r in train if r.get("task_type") == task and r.get(key) is not None]
        mapping[task] = max(set(values), key=values.count) if values else "other"
    fallback = majority_predictions([r[key] for r in test], [r[key] for r in train])
    return [mapping.get(r["task_type"], fallback[i]) for i, r in enumerate(test)]


def tfidf_logistic(train: list[dict], test: list[dict], key: str):
    known = [(r["text"], r[key]) for r in train if r.get(key) is not None]
    if not known:
        return majority_predictions([r[key] for r in test], [r[key] for r in train])
    vectorizer = TfidfVectorizer(max_features=30000, ngram_range=(1, 2))
    x_train = vectorizer.fit_transform([x for x, _ in known])
    model = LogisticRegression(max_iter=500, class_weight="balanced")
    model.fit(x_train, [y for _, y in known])
    x_test = vectorizer.transform([r["text"] for r in test])
    return model.predict(x_test).tolist()


def bootstrap_ci(y_true, y_pred, metric_fn, samples=1000, seed=42):
    rng = np.random.default_rng(seed)
    values = []
    n = len(y_true)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    for _ in range(samples):
        idx = rng.integers(0, n, n)
        values.append(metric_fn([y_true[i] for i in idx], [y_pred[i] for i in idx]))
    return {"mean": float(np.mean(values)), "ci95_low": float(np.percentile(values, 2.5)), "ci95_high": float(np.percentile(values, 97.5))}


def model_predictions(rows: list[dict], maps: dict):
    model_dir = Path("models/blueprint")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BlueprintModel(len(maps["task_labels"]), len(maps["loss_labels"]), len(maps["optimizer_labels"]), len(maps["metric_labels"]), len(maps["entity_labels"]))
    state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    predictions = {"task_type": [], "loss": [], "optimizer": [], "metrics": [], "entity_true": [], "entity_pred": []}
    with torch.no_grad():
        for row in rows:
            words = row["text"].split()
            encoded = tokenizer(words, is_split_into_words=True, return_tensors="pt", truncation=True, max_length=256)
            logits = model(**{k: v for k, v in encoded.items() if k in {"input_ids", "attention_mask", "token_type_ids"}})["logits"]
            predictions["task_type"].append(maps["task_labels"][int(logits[0].argmax(-1).item())])
            predictions["loss"].append(maps["loss_labels"][int(logits[1].argmax(-1).item())])
            predictions["optimizer"].append(maps["optimizer_labels"][int(logits[2].argmax(-1).item())])
            metric_probs = logits[3].sigmoid().squeeze(0)
            predictions["metrics"].append([maps["metric_labels"][i] for i, prob in enumerate(metric_probs) if float(prob) >= 0.5])

            word_ids = encoded.word_ids(batch_index=0)
            entity_ids = logits[4].argmax(-1).squeeze(0).tolist()
            pred_tags = []
            true_tags = []
            previous = None
            for pos, word_id in enumerate(word_ids):
                if word_id is None or word_id == previous:
                    continue
                previous = word_id
                pred_tags.append(maps["entity_labels"][entity_ids[pos]])
                true_tags.append(row.get("entity_tags", [])[word_id] if row.get("entity_tags") and word_id < len(row["entity_tags"]) else "O")
            predictions["entity_true"].append(true_tags)
            predictions["entity_pred"].append(pred_tags)
    return predictions


def main() -> None:
    train = read_jsonl("data/train.jsonl")
    val = read_jsonl("data/val.jsonl")
    test = read_jsonl("data/test.jsonl")
    user_style = read_jsonl("data/test_user_style.jsonl")
    assert_no_group_overlap(train, val, test)

    model_dir = Path("models/blueprint")
    maps = json.loads((model_dir / "label_maps.json").read_text(encoding="utf-8"))

    results: dict = {"seed": SEED, "group_overlap_test": "passed", "decisions": {}, "confusion_matrices": {},
                     "baselines": {}, "source": {}, "test_user_style": {}}

    pred = model_predictions(test, maps)
    for key in ("task_type", "loss", "optimizer"):
        y_true = [row[key] for row in test if row.get(key) is not None]
        y_pred = [pred[key][i] for i, row in enumerate(test) if row.get(key) is not None]
        accuracy = decision_metrics(y_true, y_pred)["accuracy"]
        macro_f1 = decision_metrics(y_true, y_pred)["macro_f1"]
        results["decisions"][key] = {
            "accuracy": accuracy,
            "accuracy_ci95": bootstrap_ci(y_true, y_pred, lambda yt, yp: accuracy_score(yt, yp)),
            "macro_f1": macro_f1,
            "macro_f1_ci95": bootstrap_ci(y_true, y_pred, lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)),
        }
        labels = sorted(set(y_true + y_pred))
        results["confusion_matrices"][key] = {"labels": labels,
                                               "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()}

        baseline_truth = y_true
        majority_pred = majority_predictions(baseline_truth, [row[key] for row in train])
        tfidf_pred = tfidf_logistic(train, [row for i, row in enumerate(test) if row.get(key) is not None], key)
        results["baselines"][key] = {
            "majority": decision_metrics(baseline_truth, majority_pred),
            "tfidf_logistic": decision_metrics(baseline_truth, tfidf_pred),
        }

    metric_true = [row["metrics"] or [] for row in test]
    metric_pred = pred["metrics"]
    metric_labels = maps["metric_labels"]
    metric_accuracy = float(np.mean([
        set(a) == set(b) for a, b in zip(metric_true, metric_pred)
    ]))
    results["decisions"]["metrics"] = {"subset_accuracy": metric_accuracy}

    try:
        from seqeval.metrics import f1_score as seq_f1
        results["entity_f1"] = {"seqeval": float(seq_f1(pred["entity_true"], pred["entity_pred"]))}
    except Exception:
        results["entity_f1"] = {"seqeval": None, "error": "seqeval unavailable or no entity spans"}

    real_test = [row for row in test if row.get("source") == "real"]
    real_pred = model_predictions(real_test, maps)
    for source in ("real", "synthetic"):
        rows = [row for row in test if row.get("source") == source]
        results["source"][source] = {"rows": len(rows)}

    user_pred = model_predictions(user_style, maps)
    user_results = {}
    for key in ("task_type", "loss", "optimizer"):
        paired = [(row[key], user_pred[key][i]) for i, row in enumerate(user_style)
                  if row.get(key) is not None]
        if paired:
            true = [pair[0] for pair in paired]
            pred_values = [pair[1] for pair in paired]
            user_results[key] = decision_metrics(true, pred_values)
        else:
            user_results[key] = {"accuracy": None, "macro_f1": None, "reason": "no labeled rows"}
    labeled_metric_pairs = [(set(row["metrics"]), set(user_pred["metrics"][i]))
                            for i, row in enumerate(user_style)
                            if row.get("metrics") is not None]
    user_results["metrics_subset_accuracy"] = (float(np.mean([true == pred for true, pred in labeled_metric_pairs]))
                                                if labeled_metric_pairs else None)
    results["test_user_style"] = user_results

    training = model_dir / "training.json"
    if training.exists():
        meta = json.loads(training.read_text(encoding="utf-8"))
        scores = [float(value) for value in meta.get("seed_real_val_scores", {}).values()] or [float(meta.get("best_val_macro_f1", 0.0))]
        results["mean_plus_minus_std_over_seeds"] = {"real_val_macro_f1": {"mean": float(np.mean(scores)), "std": float(np.std(scores))}, "seeds": meta.get("seeds", [])}

    (model_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
