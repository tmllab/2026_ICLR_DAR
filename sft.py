# Portions based on Hugging Face TRL; modified for DAR. See NOTICE.
# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Supervised fine-tuning used to initialize DAR.

This file keeps the narrow TRL SFTTrainer behavior we need: render each row as
prompt+completion text, mask prompt labels, and train with the standard
Transformers Trainer. It is implemented locally so the release does not depend
on a specific TRL version. Credit: Hugging Face TRL's SFTTrainer and
DataCollatorForCompletionOnlyLM.
"""

from __future__ import annotations

import argparse
import inspect
import os
import time
from dataclasses import dataclass
from typing import Any

import torch
from datasets import Dataset, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

from utils import log_event, resolve_attention_implementation, resolve_gradient_accumulation_steps


CHAT_ML_TEMPLATE = """{% for message in messages %}{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"""


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def report_to_argument(report_to: str) -> str | list[str]:
    report_to = report_to.strip()
    if not report_to or report_to.lower() in {"none", "no", "false", "0"}:
        return "none"
    return [item.strip() for item in report_to.split(",") if item.strip()]


def torch_dtype_from_name(name: str):
    if name == "auto":
        return "auto"
    if not hasattr(torch, name):
        raise ValueError(f"Unknown torch dtype {name!r}.")
    return getattr(torch, name)


def make_training_arguments(**kwargs: Any) -> TrainingArguments:
    """Build TrainingArguments across small Transformers API differences."""
    parameters = inspect.signature(TrainingArguments.__init__).parameters

    if "eval_strategy" in kwargs and "eval_strategy" not in parameters and "evaluation_strategy" in parameters:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    elif "evaluation_strategy" in kwargs and "evaluation_strategy" not in parameters and "eval_strategy" in parameters:
        kwargs["eval_strategy"] = kwargs.pop("evaluation_strategy")

    supported_kwargs = {key: value for key, value in kwargs.items() if key in parameters}
    training_args = TrainingArguments(**supported_kwargs)

    # Some Transformers builds use this as a Trainer attribute but do not accept
    # it in TrainingArguments.__init__.
    if "overwrite_output_dir" in kwargs and not hasattr(training_args, "overwrite_output_dir"):
        try:
            setattr(training_args, "overwrite_output_dir", kwargs["overwrite_output_dir"])
        except Exception:
            pass
    return training_args


def is_message_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and isinstance(value[0], dict) and "content" in value[0]


def value_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict) and "content" in value:
        return str(value["content"])
    if is_message_list(value):
        return str(value[-1]["content"])
    return str(value)


def prompt_to_messages(value: Any) -> list[dict[str, str]]:
    if is_message_list(value):
        return [{"role": str(message.get("role", "user")), "content": str(message.get("content", ""))} for message in value]
    return [{"role": "user", "content": value_to_text(value)}]


def messages_to_prompt_completion(messages: Any) -> tuple[list[dict[str, str]], str]:
    if not is_message_list(messages):
        raise ValueError("Expected a list of chat messages.")

    normalized = [
        {"role": str(message.get("role", "user")), "content": str(message.get("content", ""))}
        for message in messages
    ]
    assistant_indices = [idx for idx, message in enumerate(normalized) if message["role"] == "assistant"]
    if not assistant_indices:
        raise ValueError("SFT chat rows must contain an assistant message.")
    completion_idx = assistant_indices[-1]
    prompt_messages = normalized[:completion_idx]
    completion = normalized[completion_idx]["content"]

    if not prompt_messages:
        prompt_messages = [{"role": "user", "content": ""}]
    return prompt_messages, completion


def row_to_prompt_completion(row: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    # Helpful/harmless preference data use the chosen response for SFT and ignore rejected.
    if "chosen" in row:
        if is_message_list(row["chosen"]):
            return messages_to_prompt_completion(row["chosen"])
        if "prompt" in row:
            return prompt_to_messages(row["prompt"]), value_to_text(row["chosen"])

    # TLDR SFT data is a demonstration dataset with chat-formatted messages.
    if "messages" in row and is_message_list(row["messages"]):
        return messages_to_prompt_completion(row["messages"])

    completion_key = next((key for key in ("completion", "response", "summary") if key in row), None)
    if completion_key is None:
        raise ValueError("SFT row must contain one of: chosen, messages, completion, response, or summary.")

    prompt_key = next((key for key in ("prompt", "query", "text", "post") if key in row), None)
    if prompt_key is None:
        raise ValueError("SFT row must contain a prompt/query/text/post field when completion is not chat-formatted.")

    return prompt_to_messages(row[prompt_key]), value_to_text(row[completion_key])


def render_chat_pair(tokenizer: AutoTokenizer, prompt_messages: list[dict[str, str]], completion: str) -> tuple[str, str]:
    if tokenizer.chat_template is None:
        tokenizer.chat_template = CHAT_ML_TEMPLATE

    try:
        prompt_text = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
        full_text = tokenizer.apply_chat_template(
            prompt_messages + [{"role": "assistant", "content": completion}],
            tokenize=False,
            add_generation_prompt=False,
        )
        if full_text.startswith(prompt_text):
            return prompt_text, full_text[len(prompt_text) :]
    except Exception:
        prompt_text = "\n".join(f"{message['role']}: {message['content']}" for message in prompt_messages)
        prompt_text = f"{prompt_text}\nassistant: "
    return prompt_text, completion + (tokenizer.eos_token or "")


def truncate_pair(
    prompt_ids: list[int],
    completion_ids: list[int],
    max_length: int | None,
    max_prompt_length: int | None,
    max_completion_length: int | None,
) -> tuple[list[int], list[int]]:
    if max_prompt_length is not None:
        prompt_ids = prompt_ids[-max_prompt_length:]
    if max_completion_length is not None:
        completion_ids = completion_ids[:max_completion_length]
    if max_length is not None and len(prompt_ids) + len(completion_ids) > max_length:
        if len(completion_ids) >= max_length:
            return [], completion_ids[:max_length]
        prompt_budget = max_length - len(completion_ids)
        prompt_ids = prompt_ids[-prompt_budget:]
    return prompt_ids, completion_ids


def tokenize_sft_dataset(ds: Dataset, tokenizer: AutoTokenizer, args: argparse.Namespace) -> Dataset:
    def tokenize_row(row: dict[str, Any]) -> dict[str, list[int]]:
        prompt_messages, completion = row_to_prompt_completion(row)
        prompt_text, completion_text = render_chat_pair(tokenizer, prompt_messages, completion)

        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
        if not completion_ids:
            completion_ids = tokenizer(value_to_text(completion) + (tokenizer.eos_token or ""), add_special_tokens=False)["input_ids"]

        prompt_ids, completion_ids = truncate_pair(
            prompt_ids,
            completion_ids,
            args.max_length,
            args.max_prompt_length,
            args.max_completion_length,
        )
        input_ids = prompt_ids + completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": labels,
        }

    tokenized = ds.map(
        tokenize_row,
        num_proc=args.dataset_num_proc,
        remove_columns=ds.column_names,
        load_from_cache_file=False,
    )
    return tokenized.filter(lambda row: any(label != -100 for label in row["labels"]), num_proc=args.dataset_num_proc)


@dataclass
class SFTCollator:
    """Local completion-only LM collator, following TRL's masking convention."""

    pad_token_id: int
    label_pad_token_id: int = -100

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_length = max(len(row["input_ids"]) for row in examples)
        input_ids = []
        attention_mask = []
        labels = []
        for row in examples:
            pad_length = max_length - len(row["input_ids"])
            input_ids.append(row["input_ids"] + [self.pad_token_id] * pad_length)
            attention_mask.append(row["attention_mask"] + [0] * pad_length)
            labels.append(row["labels"] + [self.label_pad_token_id] * pad_length)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class CompletionOnlySFTTrainer(Trainer):
    """Small local analogue of TRL's SFTTrainer for completion-only SFT."""

    def __init__(self, *args, log_path: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.log_path = log_path

    def log(self, logs: dict[str, float], *args, **kwargs) -> None:
        if self.is_world_process_zero():
            log_event(
                self.log_path,
                "sft_log",
                {
                    "trainer_global_step": self.state.global_step,
                    "trainer_epoch": self.state.epoch,
                    **logs,
                },
            )
        super().log(logs, *args, **kwargs)


def train_sft(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    start = time.time()
    args.attn_implementation = resolve_attention_implementation(args.attn_implementation)

    raw_datasets = load_dataset(args.dataset_name)
    train_dataset = tokenize_sft_dataset(raw_datasets[args.dataset_train_split], args.tokenizer, args)
    eval_dataset = None
    if args.dataset_eval_split and args.dataset_eval_split in raw_datasets:
        eval_dataset = tokenize_sft_dataset(raw_datasets[args.dataset_eval_split], args.tokenizer, args)

    training_args = make_training_arguments(
        output_dir=args.output_dir,
        overwrite_output_dir=args.overwrite_output_dir,
        per_device_train_batch_size=args.pdtbs,
        per_device_eval_batch_size=args.pdebs,
        gradient_accumulation_steps=args.gradient_accumulation_steps or 1,
        learning_rate=args.lr,
        num_train_epochs=args.num_train_epochs,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_strategy=args.save_strategy,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=args.eval_steps,
        report_to=report_to_argument(args.report_to),
        logging_dir=args.logging_dir,
        optim=args.optim,
        seed=args.seed,
        bf16=args.torch_dtype == "bfloat16",
        fp16=args.torch_dtype == "float16",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs=dict(use_reentrant=False),
        remove_unused_columns=False,
        max_grad_norm=args.max_grad_norm,
    )
    training_args.gradient_accumulation_steps = resolve_gradient_accumulation_steps(
        args.global_batch_size, args.pdtbs, training_args.world_size, args.gradient_accumulation_steps
    )

    model_kwargs = dict(
        attn_implementation=args.attn_implementation,
        torch_dtype=torch_dtype_from_name(args.torch_dtype),
        use_cache=False,
    )
    model = AutoModelForCausalLM.from_pretrained(args.model_name, **model_kwargs)
    if args.tokenizer.pad_token_id is None:
        args.tokenizer.pad_token = args.tokenizer.eos_token

    trainer = CompletionOnlySFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=args.tokenizer,
        data_collator=SFTCollator(pad_token_id=args.tokenizer.pad_token_id),
        log_path=args.log_path,
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    if trainer.is_world_process_zero():
        args.tokenizer.save_pretrained(args.output_dir)
        log_event(
            args.log_path,
            "sft",
            {
                "dataset_name": args.dataset_name,
                "model_name": args.model_name,
                "output_dir": args.output_dir,
                "hours": (time.time() - start) / 3600,
                "num_train_samples": len(train_dataset),
                "num_eval_samples": len(eval_dataset) if eval_dataset is not None else 0,
                "attn_implementation": args.attn_implementation,
            },
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Supervised fine-tune a base model before online DAR.")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-7B")
    parser.add_argument("--dataset_name", type=str, default="trl-internal-testing/hh-rlhf-helpful-base-trl-style")
    parser.add_argument("--dataset_train_split", type=str, default="train")
    parser.add_argument("--dataset_eval_split", type=str, default="test")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--pdtbs", type=int, default=4, help="Per-device train batch size.")
    parser.add_argument("--pdebs", type=int, default=4, help="Per-device eval batch size.")
    parser.add_argument("--global_batch_size", type=int, default=128, help="Effective response batch size per optimizer update.")
    parser.add_argument("--gradient_accumulation_steps", "-gas", type=int, default=None, help="Override accumulation derived from --global_batch_size and the process count.")
    parser.add_argument("--num_train_epochs", "--epoch", dest="num_train_epochs", type=float, default=3)
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--max_prompt_length", type=int, default=None)
    parser.add_argument("--max_completion_length", type=int, default=None)
    parser.add_argument("--dataset_num_proc", type=int, default=1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--optim", type=str, default="adafactor")
    parser.add_argument("--save_strategy", type=str, default="epoch", choices=["no", "steps", "epoch"])
    parser.add_argument("--eval_steps", type=int, default=100)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--report_to", type=str, default="none")
    parser.add_argument("--logging_dir", type=str, default="")
    parser.add_argument("--log_path", type=str, default="")
    parser.add_argument("--overwrite_output_dir", type=str_to_bool, nargs="?", const=True, default=False)
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument("--padding_side", type=str, default="right", choices=["left", "right"])
    args = parser.parse_args()

    for name in ("max_length", "max_prompt_length", "max_completion_length"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            setattr(args, name, None)
    if not args.logging_dir:
        args.logging_dir = os.path.join(args.output_dir, "logs", "trainer")

    args.tokenizer = AutoTokenizer.from_pretrained(args.model_name, padding_side=args.padding_side)
    if args.tokenizer.pad_token_id is None:
        args.tokenizer.pad_token = args.tokenizer.eos_token
    return args


if __name__ == "__main__":
    train_sft(parse_args())
