"""Small utilities shared by the DAR release scripts."""

from __future__ import annotations

import importlib
import json
import os
import warnings
from datetime import datetime, timezone
from typing import Any

import numpy as np
import torch
from transformers import Adafactor, get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer_pt_utils import get_parameter_names
from transformers.utils import is_flash_attn_2_available


def resolve_attention_implementation(requested: str) -> str:
    """Use SDPA when the requested FlashAttention-2 backend is unavailable."""
    if requested != "flash_attention_2":
        return requested

    reason = "the package or a compatible CUDA device was not detected"
    try:
        if is_flash_attn_2_available():
            # Check the compiled extension as well as the package metadata.
            importlib.import_module("flash_attn")
            return requested
    except (ImportError, OSError) as error:
        reason = str(error)

    warnings.warn(
        f"FlashAttention-2 is unavailable ({reason}); using PyTorch SDPA. "
        "Install flash-attn as described in README.md or select "
        "--attn_implementation sdpa explicitly.",
        RuntimeWarning,
        stacklevel=2,
    )
    return "sdpa"


def tokenize_prompt(tokenizer: Any, prompt: str, max_prompt_length: int | None = None) -> list[int]:
    """Encode rendered chat text once and retain its suffix for generation and DAR."""
    if max_prompt_length is not None and max_prompt_length <= 0:
        raise ValueError("Maximum prompt length must be positive when set.")
    input_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    return input_ids[-max_prompt_length:] if max_prompt_length is not None else input_ids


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


def resolve_gradient_accumulation_steps(
    global_batch_size: int,
    per_device_batch_size: int,
    world_size: int,
    gradient_accumulation_steps: int | None = None,
) -> int:
    """Derive accumulation from the effective batch size and actual process count."""
    if min(global_batch_size, per_device_batch_size, world_size) <= 0:
        raise ValueError("Global batch size, per-device batch size, and world size must be positive.")
    if gradient_accumulation_steps is not None:
        if gradient_accumulation_steps <= 0:
            raise ValueError("Gradient accumulation steps must be positive.")
        return gradient_accumulation_steps
    micro_batch_size = per_device_batch_size * world_size
    if global_batch_size % micro_batch_size:
        raise ValueError(
            f"Global batch size {global_batch_size} must be divisible by "
            f"per-device batch size * world size ({micro_batch_size})."
        )
    return global_batch_size // micro_batch_size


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
        global_batch_size = args.global_batch_size
        steps_per_epoch = max(1, (total_online_steps + global_batch_size - 1) // global_batch_size)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=steps_per_epoch,
        )
    else:
        scheduler = get_constant_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps)

    return optimizer, scheduler
