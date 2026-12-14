import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from build_data import align_entities, synthetic_rows
from model import BlueprintModel


def test_entity_alignment_round_trip():
    text = "I have 2,000 chest X-ray images and rare pneumonia cases on one GPU."
    tags = align_entities(text)
    words = text.split()
    assert len(tags) == len(words)


def test_synthetic_has_no_task_label_strings():
    rows = synthetic_rows(600)
    labels = (
        "image-classification", "object-detection", "semantic-segmentation",
        "text-classification", "named-entity-recognition", "text-generation",
        "time-series-forecasting", "recommender-system", "anomaly-detection", "regression",
    )
    assert all(not any(label in row["text"].lower() for label in labels) for row in rows)


def test_no_group_overlap():
    def read(path):
        return [json.loads(line) for line in Path(path).read_text().splitlines() if line]
    train = read("data/train.jsonl")
    val = read("data/val.jsonl")
    test = read("data/test.jsonl")
    groups = lambda rows: {r["group"] for r in rows if r.get("group") is not None}
    assert groups(train).isdisjoint(groups(val))
    assert groups(train).isdisjoint(groups(test))
    assert groups(val).isdisjoint(groups(test))
    assert not [r for r in test if r.get("source") == "synthetic"]


def test_model_save_load(tmp_path):
    model = BlueprintModel(10, 4, 4, 7, 11)
    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    restored = BlueprintModel(10, 4, 4, 7, 11)
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))


def test_framework_inference_and_scaffold():
    from rag import infer_framework, starter_scaffold

    prediction = {
        "task_type": {"value": "image-classification", "confidence": 0.9},
        "loss": {"value": "cross_entropy", "confidence": 0.9},
        "optimizer": {"value": "adamw", "confidence": 0.9},
        "metrics": [{"value": "accuracy", "confidence": 0.9}],
        "entities": {},
    }
    rag = {"framework": infer_framework("chest X-ray images", "image-classification")}
    scaffold = starter_scaffold(prediction, rag)

    assert rag["framework"] == "PyTorch + torchvision"
    assert "nn.CrossEntropyLoss()" in scaffold
    assert "torch.optim.AdamW" in scaffold
