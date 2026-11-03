"""Generate online candidate responses for DAR."""

from __future__ import annotations

import argparse
import os
import random
import time
from typing import Any

import torch
from datasets import Dataset, load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from utils import log_event, resolve_attention_implementation, tokenize_prompt


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def checkpoint_model_name(base_model_name: str, working_dir: str, checkpoint: int) -> str:
    return os.path.join(working_dir, f"checkpoint-{checkpoint}") if checkpoint else base_model_name


def select_prompt_indices(dataset_size: int, size: int, checkpoint: int, seed: int, sequential: bool) -> list[int]:
    if size <= 0:
        return []
    if sequential:
        start = checkpoint % dataset_size
        return [(start + offset) % dataset_size for offset in range(size)]
    rng = random.Random(seed + checkpoint)
    return rng.sample(range(dataset_size), min(size, dataset_size))


def prompt_to_chat(tokenizer, prompt: str, max_prompt_length: int | None = None) -> tuple[list[dict[str, str]], str, list[int]]:
    messages = [{"role": "user", "content": prompt}]
    prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_input_ids = tokenize_prompt(tokenizer, prompt_text, max_prompt_length)
    return messages, prompt_text, prompt_input_ids


def generate(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    n_return: int,
    max_new_tokens: int,
    max_prompt_length: int | None,
    temperature: float,
    top_p: float,
    top_k: int,
) -> tuple[list[list[str]], list[list[list[int]]]]:
    if temperature <= 0 and n_return > 1:
        raise ValueError("Use a positive temperature when --n_shot/--eval_n_shot is greater than 1.")

    responses: list[str] = []
    response_ids: list[list[int]] = []
    device = next(model.parameters()).device

    for start in tqdm(range(0, len(prompts), batch_size), desc="Generating"):
        batch_prompts = prompts[start : start + batch_size]
        prompt_input_ids = [tokenize_prompt(tokenizer, prompt, max_prompt_length) for prompt in batch_prompts]
        inputs = tokenizer.pad({"input_ids": prompt_input_ids}, padding=True, return_tensors="pt").to(device)
        input_ids_repeated = [ids for ids in inputs.input_ids for _ in range(n_return)]

        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "num_return_sequences": n_return,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0:
            generation_kwargs.update(temperature=temperature, top_p=top_p, top_k=top_k)

        with torch.no_grad():
            outputs = model.generate(**inputs, **generation_kwargs)

        generated = [output_ids[len(input_ids) :] for input_ids, output_ids in zip(input_ids_repeated, outputs)]
        for ids in generated:
            if tokenizer.eos_token_id is not None and tokenizer.eos_token_id in ids:
                eos_pos = torch.nonzero(ids == tokenizer.eos_token_id, as_tuple=False)[0, 0].item()
                ids = ids[: eos_pos + 1]
            response_ids.append(ids.detach().cpu().tolist())

        responses.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))

    grouped_text = [responses[idx : idx + n_return] for idx in range(0, len(responses), n_return)]
    grouped_ids = [response_ids[idx : idx + n_return] for idx in range(0, len(response_ids), n_return)]
    return grouped_text, grouped_ids


def load_prompt_split(
    dataset_name: str,
    split: str,
    size: int,
    checkpoint: int,
    seed: int,
    sequential: bool,
    prompt_offset: int | None = None,
):
    ds = load_dataset(dataset_name)[split]
    selection_offset = checkpoint if prompt_offset is None else prompt_offset
    indices = select_prompt_indices(len(ds), size, selection_offset, seed, sequential)
    return ds.select(indices)


def save_completions(
    output_dir: str,
    log_path: str,
    stage: str,
    checkpoint: int,
    prompt_messages: list[list[dict[str, str]]],
    prompt_input_ids: list[list[int]],
    generated_text: list[list[str]],
    generated_ids: list[list[list[int]]],
    extra_columns: dict[str, Any] | None,
    hours: float,
    eos_token_id: int | None,
) -> None:
    os.makedirs(output_dir, exist_ok=True)
    payload = {
        "prompt": prompt_messages,
        "input_ids": prompt_input_ids,
        "generated_text": generated_text,
        "generated_ids": generated_ids,
        "end_with_eos": [
            [bool(ids) and eos_token_id is not None and ids[-1] == eos_token_id for ids in group]
            for group in generated_ids
        ],
    }
    if extra_columns:
        payload.update(extra_columns)
    Dataset.from_dict(payload).save_to_disk(output_dir)
    log_event(
        log_path,
        stage,
        {
            "checkpoint": checkpoint,
            "output_dir": output_dir,
            "hours": hours,
            "num_prompts": len(prompt_messages),
            "num_samples": sum(len(group) for group in generated_text),
        },
    )


def generate_completions(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    start = time.time()
    args.attn_implementation = resolve_attention_implementation(args.attn_implementation)
    model_name = checkpoint_model_name(args.model_name, args.working_dir, args.checkpoint)

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        attn_implementation=args.attn_implementation,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        use_cache=False,
    )

    checkpoint_dir = os.path.join(args.working_dir, f"checkpoint-{args.checkpoint}")
    train_output_dir = os.path.join(checkpoint_dir, "completions")
    eval_output_dir = os.path.join(checkpoint_dir, "eval", "completions")

    if args.train_size > 0 and not (args.skip_existing and os.path.exists(train_output_dir)):
        train_ds = load_prompt_split(
            args.dataset_name,
            "train",
            args.train_size,
            args.checkpoint,
            args.seed,
            sequential=True,
            prompt_offset=args.prompt_offset,
        )
        train_rows = [prompt_to_chat(tokenizer, prompt, args.max_prompt_length) for prompt in train_ds["prompt"]]
        train_messages, train_prompts, train_input_ids = zip(*train_rows)
        train_text, train_ids = generate(
            model,
            tokenizer,
            list(train_prompts),
            max(1, args.batch_size // args.train_n_shot),
            args.train_n_shot,
            args.max_new_tokens,
            args.max_prompt_length,
            args.temperature,
            args.top_p,
            args.top_k,
        )
        save_completions(
            train_output_dir,
            args.log_path,
            "generate_train",
            args.checkpoint,
            list(train_messages),
            list(train_input_ids),
            train_text,
            train_ids,
            extra_columns=None,
            hours=(time.time() - start) / 3600,
            eos_token_id=tokenizer.eos_token_id,
        )

    if args.eval_size > 0 and not (args.skip_existing and os.path.exists(eval_output_dir)):
        split = "test" if "hh-rlhf" in args.dataset_name else "validation"
        eval_ds = load_prompt_split(args.dataset_name, split, args.eval_size, args.checkpoint, args.seed, sequential=False)
        eval_rows = [prompt_to_chat(tokenizer, prompt, args.max_prompt_length) for prompt in eval_ds["prompt"]]
        eval_messages, eval_prompts, eval_input_ids = zip(*eval_rows)
        eval_text, eval_ids = generate(
            model,
            tokenizer,
            list(eval_prompts),
            max(1, args.batch_size // args.eval_n_shot),
            args.eval_n_shot,
            args.max_new_tokens,
            args.max_prompt_length,
            args.eval_temperature,
            args.top_p,
            args.top_k,
        )

        extra = {}
        if args.ref_model_name:
            del model
            torch.cuda.empty_cache()
            ref_model = AutoModelForCausalLM.from_pretrained(
                args.ref_model_name,
                attn_implementation=args.attn_implementation,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                use_cache=False,
            )
            ref_text, _ = generate(
                ref_model,
                tokenizer,
                list(eval_prompts),
                max(1, args.batch_size),
                1,
                args.max_new_tokens,
                args.max_prompt_length,
                args.eval_temperature,
                args.top_p,
                args.top_k,
            )
            extra["ref_generated_text"] = ref_text

        save_completions(
            eval_output_dir,
            args.log_path,
            "generate_eval",
            args.checkpoint,
            list(eval_messages),
            list(eval_input_ids),
            eval_text,
            eval_ids,
            extra_columns=extra,
            hours=(time.time() - start) / 3600,
            eos_token_id=tokenizer.eos_token_id,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate candidate responses for DAR online learning.")
    parser.add_argument("--dataset_name", type=str, default="trl-internal-testing/hh-rlhf-helpful-base-trl-style")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2-0.5B")
    parser.add_argument("--ref_model_name", type=str, default="")
    parser.add_argument("--working_dir", type=str, default="runs/dar")
    parser.add_argument("--checkpoint", type=int, default=0)
    parser.add_argument("--prompt_offset", type=int, default=None, help="Train split prompt offset for epoch-based pipeline runs.")
    parser.add_argument("--log_path", type=str, default="", help="Append structured pipeline logs to this JSONL file.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--train_size", type=int, default=128, help="Number of training prompts to sample.")
    parser.add_argument("--train_n_shot", type=int, default=4, help="Number of completions per training prompt.")
    parser.add_argument("--max_prompt_length", type=int, default=None, help="Maximum generation prompt token length.")
    parser.add_argument("--eval_size", type=int, default=0, help="Number of evaluation prompts to sample.")
    parser.add_argument("--eval_n_shot", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--eval_temperature", type=float, default=0.9)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--top_k", type=int, default=40)
    parser.add_argument("--skip_existing", type=str_to_bool, nargs="?", const=True, default=True)
    parser.add_argument("--attn_implementation", type=str, default="flash_attention_2")
    args = parser.parse_args()
    if args.max_prompt_length is not None and args.max_prompt_length <= 0:
        raise ValueError("--max_prompt_length must be positive when set.")
    return args


if __name__ == "__main__":
    generate_completions(parse_args())
