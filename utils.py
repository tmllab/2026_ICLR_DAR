"""Small utilities shared by the DAR release scripts."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch
from transformers import Adafactor, get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item() if value.numel() == 1 else value.detach().cpu().tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def log_event(log_path: str | None, stage: str, payload: dict[str, Any]) -> None:
    """Append one structured pipeline event as JSONL."""

    if not log_path:
        return
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        **payload,
    }
    with open(log_path, "a", encoding="utf-8") as handle:
        json.dump(event, handle, default=_json_default, sort_keys=True)
        handle.write("\n")


def create_online_optimizer_and_scheduler(model, args, weight_decay: float = 0.0):
    decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]

    optimizer_grouped_parameters = [
        {
            "params": [param for name, param in model.named_parameters() if name in decay_parameters and param.requires_grad],
            "weight_decay": weight_decay,
        },
        {
            "params": [param for name, param in model.named_parameters() if name not in decay_parameters and param.requires_grad],
            "weight_decay": 0.0,
        },
    ]

    optimizer = Adafactor(
        optimizer_grouped_parameters,
        relative_step=False,
        scale_parameter=False,
        lr=args.lr,
    )

    warmup_steps = getattr(args, "warmup_steps", 15)
    if getattr(args, "cos_scheduler", False):
        total_online_steps = getattr(args, "total_online_steps", getattr(args, "max_online_steps", 10000))
        steps_per_epoch = max(1, int(total_online_steps / 128))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=steps_per_epoch,
        )
    else:
        scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps)

    return optimizer, scheduler
