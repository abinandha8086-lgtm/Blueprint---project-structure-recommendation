#!/usr/bin/env python3
"""Shared Blueprint PyTorch model."""
from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModel

MODEL_NAME = "distilbert-base-uncased"


class BlueprintModel(nn.Module):
    def __init__(
        self,
        task_classes: int,
        loss_classes: int,
        optimizer_classes: int,
        metric_classes: int,
        entity_classes: int,
        task_weight: torch.Tensor | None = None,
        loss_weight: torch.Tensor | None = None,
        optimizer_weight: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(MODEL_NAME)
        hidden = self.encoder.config.hidden_size
        self.task_head = nn.Linear(hidden, task_classes)
        self.loss_head = nn.Linear(hidden, loss_classes)
        self.optimizer_head = nn.Linear(hidden, optimizer_classes)
        self.metric_head = nn.Linear(hidden, metric_classes)
        self.entity_head = nn.Linear(hidden, entity_classes)
        self.register_buffer("task_weight", task_weight if task_weight is not None else torch.ones(task_classes))
        self.register_buffer("loss_weight", loss_weight if loss_weight is not None else torch.ones(loss_classes))
        self.register_buffer("optimizer_weight", optimizer_weight if optimizer_weight is not None else torch.ones(optimizer_classes))

    def forward(
        self,
        input_ids,
        attention_mask,
        task=None,
        loss=None,
        optimizer=None,
        metric=None,
        metric_mask=None,
        entity=None,
        entity_mask=None,
        token_type_ids=None,
        **kwargs,
    ):
        encoder_args = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            encoder_args["token_type_ids"] = token_type_ids
        output = self.encoder(**encoder_args).last_hidden_state
        pooled = output[:, 0]
        task_logits = self.task_head(pooled)
        loss_logits = self.loss_head(pooled)
        optimizer_logits = self.optimizer_head(pooled)
        metric_logits = self.metric_head(pooled)
        entity_logits = self.entity_head(output)

        loss_value = None
        if task is not None:
            loss_value = nn.functional.cross_entropy(task_logits, task, weight=self.task_weight)
            loss_value = loss_value + masked_ce(loss_logits, loss, self.loss_weight)
            loss_value = loss_value + masked_ce(optimizer_logits, optimizer, self.optimizer_weight)
            metric_loss = nn.functional.binary_cross_entropy_with_logits(metric_logits, metric, reduction="none").mean(dim=1)
            loss_value = loss_value + (metric_loss * metric_mask).sum() / metric_mask.sum().clamp_min(1.0)
            active = entity_mask.bool()
            if active.any():
                loss_value = loss_value + nn.functional.cross_entropy(entity_logits[active], entity[active])
        return {"logits": (task_logits, loss_logits, optimizer_logits, metric_logits, entity_logits), "loss": loss_value}


def masked_ce(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    mask = target.ne(-100)
    if not mask.any():
        return logits.sum() * 0.0
    return nn.functional.cross_entropy(logits[mask], target[mask], weight=weight)
