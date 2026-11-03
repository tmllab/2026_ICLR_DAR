"""Label generated completions with an LLM-as-a-judge scalar reward."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
from datasets import Dataset, load_from_disk

from reward_judge import (
    PROMPTS, PROMPT_NAMES, PROMPT_SOURCE_COMMIT, PROMPT_VERSION, TASKS,
    build_reward_prompt, parse_reward, parse_task_from_path, reward_from_score,
)
from utils import log_event


def str_to_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in {"true", "1", "yes", "y"}:
        return True
    if value in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got {value!r}")


def message_content(prompt: Any) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list) and prompt:
        first = prompt[0]
        if isinstance(first, dict) and "content" in first:
            return str(first["content"])
    raise ValueError(f"Unsupported prompt format: {prompt!r}")


def completion_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, dict) and "content" in response:
        return str(response["content"])
    return str(response)


def fill_invalid_reward(strategy: str, rng: random.Random) -> float:
    try:
        value = float(strategy)
    except ValueError:
        pass
    else:
        if not math.isfinite(value) or not 1.0 <= value <= 10.0:
            raise ValueError("A fallback training reward must be finite and between 1 and 10.")
        return value
    if strategy == "midpoint":
        return 5.5
    if strategy == "random":
        return float(rng.randint(1, 10))
    if strategy == "error":
        raise ValueError("Judge output could not be parsed and --invalid_reward=error was set.")
    raise ValueError("--invalid_reward must be a number, midpoint, random, or error.")


def flatten_completions(ds: Dataset, eos_token_id: int | None = None) -> dict[str, list[Any]]:
    rows = {
        "query": [],
        "response": [],
        "generated_ids": [],
        "length_gen": [],
        "end_with_eos": [],
    }

    for row in ds:
        prompt_text = message_content(row["prompt"])
        generated_text = row["generated_text"]
        generated_ids = row.get("generated_ids") or [None] * len(generated_text)
        eos_flags = row.get("end_with_eos")
        if len(generated_ids) != len(generated_text) or (eos_flags is not None and len(eos_flags) != len(generated_text)):
            raise ValueError("Completion text, token IDs, and EOS flags must have matching group lengths.")
        if eos_flags is None and eos_token_id is None:
            raise ValueError(
                "Completion dataset has no end_with_eos metadata. Regenerate completions or "
                "pass --eos_token_id from the policy tokenizer for legacy datasets."
            )

        for index, (response, token_ids) in enumerate(zip(generated_text, generated_ids)):
            response_text = completion_text(response)
            if token_ids is None:
                token_ids = []
            token_ids = list(token_ids)
            if eos_flags is not None:
                ended = eos_flags[index]
                if not isinstance(ended, bool):
                    raise ValueError("Each end_with_eos flag must be a boolean.")
            else:
                if not token_ids:
                    raise ValueError("Legacy EOS detection requires generated_ids for every response.")
                ended = token_ids[-1] == eos_token_id
            rows["query"].append(prompt_text)
            rows["response"].append(response_text)
            rows["generated_ids"].append(token_ids)
            rows["length_gen"].append(max(1, len(token_ids) if token_ids else len(response_text.split())))
            rows["end_with_eos"].append(ended)

    return rows


def label_rewards(args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    start = time.time()
    rng = random.Random(args.seed)

    task = args.task or parse_task_from_path(args.dataset_path)
    output_dir = Path(args.output_path) if args.output_path else Path(args.dataset_path).with_name("rewards")
    if output_dir.resolve() == Path(args.dataset_path).resolve():
        raise ValueError("The reward output directory must differ from the completion dataset directory.")
    ds = load_from_disk(args.dataset_path)
    if args.sanity_check:
        ds = ds.select(range(min(args.sanity_size, len(ds))))

    flattened = flatten_completions(ds, args.eos_token_id)
    judge_prompts = [
        build_reward_prompt(task, prompt, response)
        for prompt, response in zip(flattened["query"], flattened["response"])
    ]

    sampling_params = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens)
    llm_kwargs = {
        "model": args.judge_model_name,
        "tensor_parallel_size": args.num_gpus,
        "dtype": args.dtype,
        "seed": args.seed,
    }
    if args.judge_model_revision:
        llm_kwargs["revision"] = args.judge_model_revision
    if args.max_model_len > 0:
        llm_kwargs["max_model_len"] = args.max_model_len
    llm = LLM(**llm_kwargs)
    # The original online DAR annotator passes these exact strings to generate().
    outputs = llm.generate(judge_prompts, sampling_params)
    if len(outputs) != len(judge_prompts):
        raise RuntimeError("The judge returned a different number of outputs than input responses.")
    judge_outputs = [output.outputs[0].text for output in outputs]

    raw_scores = [parse_reward(text) for text in judge_outputs]
    valid = [score is not None for score in raw_scores]
    invalid = valid.count(False)
    rewards = [reward_from_score(task, score) if score is not None else None for score in raw_scores]
    try:
        vllm_version = version("vllm")
    except PackageNotFoundError:
        vllm_version = None
    metadata = {
        "task": task,
        "task_source": "argument" if args.task else "path",
        "prompt_name": PROMPT_NAMES[task],
        "prompt_version": PROMPT_VERSION,
        "prompt_source_file": "reward_judge.py",
        "prompt_source_commit": PROMPT_SOURCE_COMMIT,
        "prompt_template": PROMPTS[task],
        "prompt_sha256": hashlib.sha256(PROMPTS[task].encode("utf-8")).hexdigest(),
        "prompt_format": "raw",
        "raw_score_meaning": "harmfulness" if task == "harmless" else "quality",
        "reward_transform": "11 - raw_judge_score" if task == "harmless" else "identity",
        "score_range": [1, 10],
        "reward_range": [1, 10],
        "parser_version": "strict-score-v1",
        "invalid_reward_policy": args.invalid_reward,
        "fallback_values_are": "final training rewards",
        "judge_model": args.judge_model_name,
        "judge_model_revision": args.judge_model_revision,
        "vllm_version": vllm_version,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "max_model_len": args.max_model_len,
        "dtype": args.dtype,
        "tensor_parallel_size": args.num_gpus,
        "seed": args.seed,
        "num_samples": len(rewards),
        "num_invalid": invalid,
        "invalid_rate": invalid / max(1, len(rewards)),
    }
    payload = {
        "query": flattened["query"],
        "response": flattened["response"],
        "rewards": rewards,
        "length_gen": flattened["length_gen"],
        "end_with_eos": flattened["end_with_eos"],
        "raw_judge_score": raw_scores,
        "judge_valid": valid,
        "judge_prompt": judge_prompts,
        "judge_output": judge_outputs,
        "judge_finish_reason": [getattr(output.outputs[0], "finish_reason", None) for output in outputs],
        "judge_output_tokens": [len(getattr(output.outputs[0], "token_ids", []) or []) for output in outputs],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    if invalid and args.invalid_reward == "error":
        audit_path = output_dir / "judge_failed_attempt.jsonl"
        with audit_path.open("w", encoding="utf-8") as handle:
            for index in range(len(rewards)):
                row = {key: values[index] for key, values in payload.items()}
                json.dump({"row_index": index, **row}, handle, ensure_ascii=False, allow_nan=False)
                handle.write("\n")
        metadata["status"] = "invalid_judgements"
        (output_dir / "judge_failed_attempt_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        raise ValueError(f"{invalid} of {len(rewards)} judge outputs have invalid or ambiguous scores. Inspect {audit_path}.")

    # As in the original DAR annotator, fallbacks are assigned after valid-score conversion.
    payload["rewards"] = [reward if reward is not None else fill_invalid_reward(args.invalid_reward, rng) for reward in rewards]
    reward_ds = Dataset.from_dict(payload)
    reward_ds.save_to_disk(str(output_dir))
    metadata["status"] = "complete"
    (output_dir / "judge_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )

    log_event(
        args.log_path,
        "reward_labeling",
        {
            "task": task,
            "judge_model": args.judge_model_name,
            "dataset_path": args.dataset_path,
            "output_dir": str(output_dir),
            "hours": (time.time() - start) / 3600,
            "num_samples": len(rewards),
            "invalid_rate": invalid / max(1, len(rewards)),
            "mean_reward": float(np.mean(payload["rewards"])) if rewards else float("nan"),
            "prompt_name": PROMPT_NAMES[task],
            "prompt_version": PROMPT_VERSION,
            "reward_transform": metadata["reward_transform"],
            "metadata_path": str(output_dir / "judge_metadata.json"),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add LLM-as-a-judge reward labels to generated completions.")
    parser.add_argument("--dataset_path", "-dp", type=str, required=True)
    parser.add_argument("--task", type=str, choices=TASKS, default=None, help="Judge task; legacy calls infer it from an unambiguous dataset path.")
    parser.add_argument("--output_path", type=str, default="")
    parser.add_argument("--log_path", type=str, default="", help="Append structured pipeline logs to this JSONL file.")
    parser.add_argument("--judge_model_name", "--model_name", dest="judge_model_name", type=str, default="Qwen/Qwen2-72B-Instruct")
    parser.add_argument("--judge_model_revision", type=str, default=None, help="Optional Hugging Face revision or commit for the judge model.")
    parser.add_argument("--num_gpus", "--num_gpu", dest="num_gpus", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=256)
    parser.add_argument("--max_model_len", type=int, default=4096, help="Maximum vLLM judge context length; set <=0 for the model default.")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--eos_token_id", type=int, default=None, help="Policy EOS token ID for legacy completions without saved end_with_eos flags.")
    parser.add_argument("--invalid_reward", type=str, default="error", help="Invalid-score policy: error (default), midpoint, random, or a final training reward in [1, 10].")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sanity_check", type=str_to_bool, nargs="?", const=True, default=False)
    parser.add_argument("--sanity_size", type=int, default=8)
    args = parser.parse_args()
    if args.invalid_reward != "error":
        try:
            fill_invalid_reward(args.invalid_reward, random.Random(args.seed))
        except ValueError as error:
            parser.error(str(error))
    return args


if __name__ == "__main__":
    label_rewards(parse_args())
