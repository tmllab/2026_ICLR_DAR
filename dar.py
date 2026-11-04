# Portions based on Hugging Face TRL; modified for DAR. See NOTICE.
# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dual-regularized Advantage Regression (DAR) training.

The reward dataset consumed by this script is produced by ``reward_labeling.py``.
It is a flattened Hugging Face dataset with at least these columns:

    query, response, rewards, length_gen, end_with_eos

Each row is one prompt-response sample. Rows sampled for the same prompt should
be contiguous so the per-prompt baseline can be estimated with ``--n_shot``.
"""

from __future__ import annotations

import argparse
import math
import os
import time
from dataclasses import dataclass
from typing import Any

import torch
from datasets import Dataset, load_from_disk
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from utils import (
    create_online_optimizer_and_scheduler,
    log_event,
    resolve_attention_implementation,
    resolve_gradient_accumulation_steps,
    tokenize_prompt,
)


IM_END = "<|im_end|>\n"
OPTIMIZER_NAME = "optimizer.pt"
SCHEDULER_NAME = "scheduler.pt"


def pad_tensors(tensors: list[torch.Tensor], padding_value: int, padding_side: str = "right") -> torch.Tensor:
    max_length = max(tensor.size(0) for tensor in tensors)
    padded = torch.full((len(tensors), max_length), padding_value, dtype=tensors[0].dtype)
    for idx, tensor in enumerate(tensors):
        if padding_side == "left":
            padded[idx, -tensor.size(0) :] = tensor
        else:
            padded[idx, : tensor.size(0)] = tensor
    return padded


@dataclass
class DARCollator:
    """Collate tokenized prompt/completion rows for weighted SFT."""

    pad_token_id: int

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        prompt_input_ids = [torch.tensor(row["prompt_input_ids"], dtype=torch.long) for row in examples]
        prompt_attention_mask = [torch.ones_like(ids) for ids in prompt_input_ids]
        completion_input_ids = [torch.tensor(row["completion_input_ids"], dtype=torch.long) for row in examples]
        completion_attention_mask = [torch.ones_like(ids) for ids in completion_input_ids]

        batch = {
            "prompt_input_ids": pad_tensors(prompt_input_ids, padding_value=self.pad_token_id, padding_side="left"),
            "prompt_attention_mask": pad_tensors(prompt_attention_mask, padding_value=0, padding_side="left"),
            "completion_input_ids": pad_tensors(completion_input_ids, padding_value=self.pad_token_id),
            "completion_attention_mask": pad_tensors(completion_attention_mask, padding_value=0),
        }
        for key in ("rewards", "length_gen", "r_norm", "values", "adv", "adv_norm", "reference_logps", "mu_logps"):
            if key in examples[0]:
                batch[key] = torch.tensor([row[key] for row in examples], dtype=torch.float32)
        return batch


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def completion_eos_suffix(tokenizer: AutoTokenizer) -> str:
    if tokenizer.eos_token == "<|im_end|>":
        return IM_END
    return tokenizer.eos_token or ""


def format_prompt(tokenizer: AutoTokenizer, query: str) -> str:
    messages = [{"role": "user", "content": query}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def format_completion(tokenizer: AutoTokenizer, response: str, end_with_eos: bool) -> str:
    if not end_with_eos:
        return response
    return response + completion_eos_suffix(tokenizer)


def tokenize_rewards_dataset(
    ds: Dataset,
    tokenizer: AutoTokenizer,
    max_prompt_length: int | None,
    max_completion_length: int | None,
) -> Dataset:
    """Render chat rows and keep only the fields needed by the DAR objective."""

    def tokenize_row(row: dict[str, Any]) -> dict[str, list[int]]:
        prompt = format_prompt(tokenizer, str(row["query"]))
        completion = format_completion(tokenizer, str(row["response"]), bool(row.get("end_with_eos", True)))

        prompt_input_ids = tokenize_prompt(tokenizer, prompt, max_prompt_length)
        completion_input_ids = tokenizer(completion, add_special_tokens=False)["input_ids"]

        if max_completion_length is not None:
            completion_input_ids = completion_input_ids[:max_completion_length]

        return {
            "prompt_input_ids": prompt_input_ids,
            "completion_input_ids": completion_input_ids,
        }

    keep_columns = {"rewards", "length_gen", "r_norm", "values", "adv", "adv_norm"}
    remove_columns = [column for column in ds.column_names if column not in keep_columns]
    return ds.map(tokenize_row, num_proc=1, remove_columns=remove_columns, load_from_cache_file=False)


class DARTrainer(Trainer):
    """Trainer for the DAR weighted-SFT objective."""

    def __init__(
        self,
        *args,
        ref_model: AutoModelForCausalLM,
        max_length: int | None,
        beta_mu: float,
        beta_ref: float,
        len_norm: bool,
        adv_clip: float,
        weight_norm: bool,
        weight_clip: float,
        log_path: str,
        checkpoint: int,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        # This custom loss returns a response mean; Trainer must scale it for accumulation.
        self.model_accepts_loss_kwargs = False
        self.ref_model = ref_model.to(self.args.device)
        self.ref_model.eval()
        self.max_length = max_length
        self.beta_mu = beta_mu
        self.beta_ref = beta_ref
        self.len_norm = len_norm
        self.adv_clip = adv_clip
        self.weight_norm = weight_norm
        self.weight_clip = weight_clip
        self.log_path = log_path
        self.checkpoint = checkpoint
        self._precomputed_logps = False
        self._last_dar_metrics: dict[str, float] = {}

    def pipeline_global_step(self) -> int:
        world_size = max(1, getattr(self.args, "world_size", 1))
        examples_per_step = self.args.per_device_train_batch_size * self.args.gradient_accumulation_steps * world_size
        local_examples = min(self.state.global_step * examples_per_step, len(self.train_dataset))
        return self.checkpoint + local_examples

    def dar_forward(self, model: AutoModelForCausalLM, batch: dict[str, Any]):
        """Return summed completion log probabilities for a padded batch."""

        prompt_input_ids = batch["prompt_input_ids"]
        prompt_attention_mask = batch["prompt_attention_mask"]
        completion_input_ids = batch["completion_input_ids"]
        completion_attention_mask = batch["completion_attention_mask"]

        input_ids = torch.cat((prompt_input_ids, completion_input_ids), dim=1)
        attention_mask = torch.cat((prompt_attention_mask, completion_attention_mask), dim=1)
        loss_mask = torch.cat((torch.zeros_like(prompt_attention_mask), completion_attention_mask), dim=1)

        # Left-flush the padded batch so attention work is not spent on leading pads.
        for row_idx in range(attention_mask.size(0)):
            first_token = torch.nonzero(attention_mask[row_idx], as_tuple=False)[0].item()
            input_ids[row_idx] = torch.roll(input_ids[row_idx], shifts=-first_token)
            attention_mask[row_idx] = torch.roll(attention_mask[row_idx], shifts=-first_token)
            loss_mask[row_idx] = torch.roll(loss_mask[row_idx], shifts=-first_token)

        empty_cols = torch.sum(attention_mask, dim=0) == 0
        first_empty_col = torch.nonzero(empty_cols, as_tuple=False)[0].item() if empty_cols.any() else attention_mask.size(1)
        input_ids = input_ids[:, :first_empty_col]
        attention_mask = attention_mask[:, :first_empty_col]
        loss_mask = loss_mask[:, :first_empty_col]

        if self.max_length is not None:
            input_ids = input_ids[:, : self.max_length]
            attention_mask = attention_mask[:, : self.max_length]
            loss_mask = loss_mask[:, : self.max_length]

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:].clone()
        loss_mask = loss_mask[:, 1:].bool()

        labels[~loss_mask] = 0
        per_token_logps = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)
        per_token_logps[~loss_mask] = 0
        return per_token_logps.sum(-1), logits

    def compute_log_probs(self, batch: dict[str, Any], model: AutoModelForCausalLM) -> torch.Tensor:
        with torch.no_grad():
            return self.dar_forward(model, batch)[0]

    def precompute_dataloader(self) -> DataLoader:
        dataloader_params = {
            "batch_size": self.args.per_device_train_batch_size,
            "collate_fn": self.data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "shuffle": False,
        }
        return self.accelerator.prepare(DataLoader(self.train_dataset, **dataloader_params))

    def get_train_dataloader(self) -> DataLoader:
        """Precompute reference and sampling-policy log probabilities once per DAR step."""

        if self._precomputed_logps:
            return super().get_train_dataloader()

        reference_logps = []
        for batch in tqdm(self.precompute_dataloader(), desc="Reference log probabilities"):
            logps = self.compute_log_probs(batch, self.ref_model)
            reference_logps.append(self.accelerator.gather_for_metrics(logps).cpu())
            torch.cuda.empty_cache()
        self.train_dataset = self.train_dataset.add_column("reference_logps", torch.cat(reference_logps).float().numpy())

        mu_logps = []
        for batch in tqdm(self.precompute_dataloader(), desc="Sampling-policy log probabilities"):
            logps = self.compute_log_probs(batch, self.model)
            mu_logps.append(self.accelerator.gather_for_metrics(logps).cpu())
            torch.cuda.empty_cache()
        self.train_dataset = self.train_dataset.add_column("mu_logps", torch.cat(mu_logps).float().numpy())

        self._precomputed_logps = True
        return super().get_train_dataloader()

    def compute_loss(
        self,
        model: AutoModelForCausalLM,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):
        loss, metrics = self.get_batch_loss_metrics(model, inputs)
        self._last_dar_metrics = metrics
        if return_outputs:
            return loss, metrics
        return loss

    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        include_dar_metrics = "loss" in logs or "learning_rate" in logs
        if include_dar_metrics and self._last_dar_metrics:
            logs = {**logs, **self._last_dar_metrics}
        trainer_global_step = self.state.global_step
        pipeline_global_step = self.pipeline_global_step()
        if self.is_world_process_zero():
            log_event(
                self.log_path,
                "train_log",
                {
                    "checkpoint": self.checkpoint,
                    "trainer_global_step": trainer_global_step,
                    "pipeline_global_step": pipeline_global_step,
                    "trainer_epoch": self.state.epoch,
                    **logs,
                },
            )
        try:
            self.state.global_step = pipeline_global_step
            super().log(logs, *args, **kwargs)
        finally:
            self.state.global_step = trainer_global_step

    def get_batch_loss_metrics(self, model: AutoModelForCausalLM, batch: dict[str, Any]):
        """DAR loss: weighted SFT with advantage and dual KL-derived weights."""

        policy_logps = self.dar_forward(model, batch)[0]
        reference_logps = batch["reference_logps"]
        mu_logps = batch["mu_logps"]
        rewards = batch["rewards"]
        r_norm = batch["r_norm"]
        values = batch["values"]
        adv = batch["adv"]
        adv_norm = batch["adv_norm"]
        length_gen = batch["length_gen"].clamp_min(1)

        denom = self.beta_mu + self.beta_ref
        # Combine the exponents before exponentiating: either factor can overflow
        # or underflow even when their product is within the clipping range.
        adv_log_weights = adv_norm.float() / denom
        reg_log_weights = (reference_logps.float() - mu_logps.float()) * (self.beta_ref / denom)
        log_weights = adv_log_weights + reg_log_weights
        if self.weight_clip > 0:
            log_weights = torch.clamp(log_weights, max=math.log(self.weight_clip))
        if self.weight_norm:
            log_weights = log_weights - self.adv_clip / denom
        weights = torch.exp(log_weights)
        if not torch.isfinite(weights).all():
            raise FloatingPointError(
                "DAR weights are non-finite; check rewards/log probabilities and use a positive --weight_clip."
            )

        losses = -weights * policy_logps
        if self.len_norm:
            losses = losses / length_gen

        metrics = {
            "rewards/mean": rewards.mean().detach().float().item(),
            "r_norm/mean": r_norm.mean().detach().float().item(),
            "values/mean": values.mean().detach().float().item(),
            "adv/mean": adv.mean().detach().float().item(),
            "adv_norm/mean": adv_norm.mean().detach().float().item(),
            "mu_logps/mean": mu_logps.mean().detach().float().item(),
            "ref_logps/mean": reference_logps.mean().detach().float().item(),
            "reg_log_weights/mean": reg_log_weights.mean().detach().float().item(),
            "adv_log_weights/mean": adv_log_weights.mean().detach().float().item(),
            "length_gen/mean": length_gen.mean().detach().float().item(),
            "weights/mean": weights.mean().detach().float().item(),
            "weights/max": weights.max().detach().float().item(),
            "weights/min": weights.min().detach().float().item(),
        }
        return losses.mean(), metrics


def normalize_rewards(rewards: torch.Tensor, method: str) -> torch.Tensor:
    if method == "none":
        return rewards
    if method == "min_max":
        return (rewards - 1.0) / 9.0
    if method in {"z_score", "centered_min_max"}:
        return (rewards - 1.0) / 9.0 * 2.0 - 1.0
    if method == "mean":
        return (rewards - rewards.mean()) / (rewards.std() + 1e-8)
    raise ValueError(f"Unknown reward normalization method: {method}")


def estimate_values(r_norm: torch.Tensor, n_shot: int) -> torch.Tensor:
    if n_shot <= 1:
        return torch.zeros_like(r_norm)

    values: list[float] = []
    for start in range(0, len(r_norm), n_shot):
        value = r_norm[start : start + n_shot].mean().item()
        values.extend([value] * len(r_norm[start : start + n_shot]))
    return torch.tensor(values, dtype=torch.float32)


def prepare_rewards_dataset(ds: Dataset, args: argparse.Namespace) -> Dataset:
    required = {"query", "response", "rewards"}
    missing = required - set(ds.column_names)
    if missing:
        raise ValueError(f"Reward dataset is missing required columns: {sorted(missing)}")

    if args.sanity_check:
        ds = ds.select(range(min(args.sanity_size, len(ds))))

    def add_missing_columns(row: dict[str, Any]) -> dict[str, Any]:
        if "length_gen" not in row or row["length_gen"] is None:
            row["length_gen"] = max(1, len(str(row["response"]).split()))
        if "end_with_eos" not in row or row["end_with_eos"] is None:
            row["end_with_eos"] = True
        return row

    ds = ds.map(add_missing_columns, num_proc=1, load_from_cache_file=False)

    rewards = torch.tensor(ds["rewards"], dtype=torch.float32)
    if args.eos_penalty != "no" and "end_with_eos" in ds.column_names:
        eos_penalty = float(args.eos_penalty)
        rewards = torch.tensor([reward if ended else eos_penalty for reward, ended in zip(rewards.tolist(), ds["end_with_eos"])])

    r_norm = normalize_rewards(rewards, args.r_norm)
    values = estimate_values(r_norm, args.n_shot)
    adv = r_norm - values
    adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8) if args.adv_norm else adv
    if args.adv_clip > 0:
        adv_norm = torch.clamp(adv_norm, max=args.adv_clip)

    for name, values_to_add in {
        "r_norm": r_norm.tolist(),
        "values": values.tolist(),
        "adv": adv.tolist(),
        "adv_norm": adv_norm.tolist(),
    }.items():
        if name in ds.column_names:
            ds = ds.remove_columns(name)
        ds = ds.add_column(name, values_to_add)
    return ds


def build_trainer(
    model: AutoModelForCausalLM,
    ref_model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    training_args: TrainingArguments,
    train_dataset: Dataset,
    optimizer: torch.optim.Optimizer,
    lr_scheduler: Any,
    dar_args: argparse.Namespace,
    max_length: int,
) -> DARTrainer:
    return DARTrainer(
        model=model,
        ref_model=ref_model,
        args=training_args,
        train_dataset=train_dataset,
        optimizers=(optimizer, lr_scheduler),
        data_collator=DARCollator(pad_token_id=tokenizer.pad_token_id),
        max_length=max_length,
        beta_mu=dar_args.beta_mu,
        beta_ref=dar_args.beta_ref,
        len_norm=dar_args.len_norm,
        adv_clip=dar_args.adv_clip,
        weight_norm=dar_args.weight_norm,
        weight_clip=dar_args.weight_clip,
        log_path=dar_args.log_path,
        checkpoint=dar_args.checkpoint,
    )


def load_optimizer_and_scheduler(trainer: DARTrainer, checkpoint_dir: str) -> None:
    optimizer_path = os.path.join(checkpoint_dir, OPTIMIZER_NAME)
    scheduler_path = os.path.join(checkpoint_dir, SCHEDULER_NAME)
    if not os.path.exists(optimizer_path) or not os.path.exists(scheduler_path):
        raise FileNotFoundError(f"Missing optimizer or scheduler state in {checkpoint_dir}")

    trainer.optimizer.load_state_dict(torch.load(optimizer_path, map_location="cpu"))
    trainer.lr_scheduler.load_state_dict(torch.load(scheduler_path, map_location="cpu"))


def save_optimizer_and_scheduler(trainer: DARTrainer, output_dir: str) -> None:
    if not trainer.is_world_process_zero():
        return
    os.makedirs(output_dir, exist_ok=True)
    torch.save(trainer.optimizer.state_dict(), os.path.join(output_dir, OPTIMIZER_NAME))
    torch.save(trainer.lr_scheduler.state_dict(), os.path.join(output_dir, SCHEDULER_NAME))


def report_to_argument(report_to: str) -> str | list[str]:
    report_to = report_to.strip()
    if not report_to or report_to.lower() in {"none", "no", "false", "0"}:
        return "none"
    return [item.strip() for item in report_to.split(",") if item.strip()]


def train_dar(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    start = time.time()
    args.attn_implementation = resolve_attention_implementation(args.attn_implementation)

    checkpoint_dir = os.path.join(args.working_path, f"checkpoint-{args.checkpoint}")
    reward_dir = os.path.join(checkpoint_dir, "rewards")
    ds = prepare_rewards_dataset(load_from_disk(reward_dir), args)
    output_dir = os.path.join(args.working_path, f"checkpoint-{args.checkpoint + len(ds)}")

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=args.pdtbs,
        gradient_accumulation_steps=args.gradient_accumulation_steps or 1,
        logging_steps=1,
        save_strategy="no",
        report_to=report_to_argument(args.report_to),
        logging_dir=args.logging_dir,
        logging_first_step=True,
        num_train_epochs=1,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs=dict(use_reentrant=False),
        seed=args.seed,
        remove_unused_columns=False,
        max_grad_norm=args.max_grad_norm,
    )
    training_args.gradient_accumulation_steps = resolve_gradient_accumulation_steps(
        args.global_batch_size, args.pdtbs, training_args.world_size, args.gradient_accumulation_steps
    )
    args.global_batch_size = args.pdtbs * training_args.world_size * training_args.gradient_accumulation_steps
    if len(ds) % args.global_batch_size:
        raise ValueError(
            f"Reward dataset has {len(ds)} responses; expected a multiple of the effective batch size "
            f"({args.global_batch_size}). Drop the incomplete online batch or use a compatible --global_batch_size."
        )

    model_name = checkpoint_dir if args.checkpoint != 0 else args.model_name
    model_kwargs = dict(attn_implementation=args.attn_implementation, torch_dtype=torch.bfloat16, use_cache=False)
    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    ref_model = AutoModelForCausalLM.from_pretrained(args.ref_model_name, **model_kwargs)
    ds = tokenize_rewards_dataset(
        ds,
        tokenizer,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
    )

    optimizer, lr_scheduler = create_online_optimizer_and_scheduler(model, args, args.weight_decay)
    trainer = build_trainer(model, ref_model, tokenizer, training_args, ds, optimizer, lr_scheduler, args, args.max_length)

    if args.checkpoint != 0:
        load_optimizer_and_scheduler(trainer, model_name)

    trainer.train()
    trainer.save_model(output_dir)
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(output_dir)
    save_optimizer_and_scheduler(trainer, output_dir)
    if trainer.is_world_process_zero():
        log_event(
            args.log_path,
            "train",
            {
                "checkpoint": args.checkpoint,
                "reward_dir": reward_dir,
                "output_dir": output_dir,
                "hours": (time.time() - start) / 3600,
                "num_samples": len(ds),
                "global_batch_size": args.global_batch_size,
                "optimizer_updates": trainer.state.global_step,
                "attn_implementation": args.attn_implementation,
            },
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a policy with Dual-regularized Advantage Regression.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-0.5B")
    parser.add_argument("--ref_model_name", type=str, default="Qwen/Qwen2-0.5B")
    parser.add_argument("--working_path", type=str, required=True)
    parser.add_argument("--checkpoint", type=int, default=0)
    parser.add_argument("--pdtbs", type=int, default=4, help="Per-device train batch size.")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--global_batch_size", type=int, default=128, help="Effective response batch size per optimizer update.")
    parser.add_argument("--gradient_accumulation_steps", "-gas", type=int, default=None, help="Override accumulation derived from --global_batch_size and the process count.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_length", type=int, default=512, help="Maximum total prompt+completion sequence length.")
    parser.add_argument("--max_prompt_length", type=int, default=256, help="Maximum prompt token length before the completion.")
    parser.add_argument(
        "--max_completion_length",
        "--max_response_length",
        dest="max_completion_length",
        type=int,
        default=256,
        help="Maximum completion/response token length.",
    )
    parser.add_argument("--log_path", type=str, default="", help="Append structured pipeline logs to this JSONL file.")
    parser.add_argument("--total_online_steps", type=int, default=None, help="Total generated response count used for scheduler planning.")
    parser.add_argument("--max_online_steps", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--beta_ref", type=float, default=0.005)
    parser.add_argument("--beta_mu", type=float, default=0.045)
    parser.add_argument("--len_norm", type=str_to_bool, nargs="?", const=True, default=False)
    parser.add_argument("--n_shot", type=int, default=4)
    parser.add_argument("--eos_penalty", type=str, default="no")
    parser.add_argument("--max_grad_norm", type=float, default=0)
    parser.add_argument("--weight_clip", type=float, default=20)
    parser.add_argument("--adv_clip", type=float, default=0)
    parser.add_argument("--r_norm", type=str, default="z_score", choices=["none", "min_max", "z_score", "centered_min_max", "mean"])
    parser.add_argument("--adv_norm", type=str_to_bool, nargs="?", const=True, default=True)
    parser.add_argument("--sanity_check", type=str_to_bool, nargs="?", const=True, default=False)
    parser.add_argument("--sanity_size", type=int, default=32)
    parser.add_argument("--cos_scheduler", type=str_to_bool, nargs="?", const=True, default=False)
    parser.add_argument("--weight_decay", type=float, default=0)
    parser.add_argument("--weight_norm", type=str_to_bool, nargs="?", const=True, default=False)
    parser.add_argument("--report_to", type=str, default="none", help="Optional Trainer integrations, e.g. tensorboard or wandb.")
    parser.add_argument("--logging_dir", type=str, default="", help="Shared Trainer logging directory when report_to is enabled.")
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2")
    args = parser.parse_args()
    regularization_sum = args.beta_ref + args.beta_mu
    if (
        any(not math.isfinite(value) or value < 0 for value in (args.beta_ref, args.beta_mu))
        or not math.isfinite(regularization_sum)
        or regularization_sum <= 0
    ):
        parser.error("--beta_ref and --beta_mu must be finite and nonnegative, with a finite positive sum.")
    if not math.isfinite(args.weight_clip):
        parser.error("--weight_clip must be finite; use a positive value to bound DAR weights.")
    if args.max_length <= 0:
        raise ValueError("--max_length must be positive.")
    if args.max_prompt_length <= 0:
        raise ValueError("--max_prompt_length must be positive.")
    if args.max_completion_length <= 0:
        raise ValueError("--max_completion_length must be positive.")
    if args.max_prompt_length + args.max_completion_length > args.max_length:
        raise ValueError("--max_prompt_length + --max_completion_length must be <= --max_length.")
    if not args.logging_dir:
        args.logging_dir = os.path.join(args.working_path, "logs", "tensorboard")
    if args.total_online_steps is None:
        args.total_online_steps = args.max_online_steps if args.max_online_steps is not None else 10000
    args.max_online_steps = args.total_online_steps
    return args


if __name__ == "__main__":
    train_dar(parse_args())
