"""Label generated completions with an LLM-as-a-judge scalar reward."""

from __future__ import annotations

import argparse
import random
import time
from typing import Any

import numpy as np
from datasets import Dataset, load_from_disk
from vllm import LLM, SamplingParams

from reward_judge import build_reward_prompt, parse_reward, parse_task_from_path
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
        return float(strategy)
    except ValueError:
        pass
    if strategy == "midpoint":
        return 5.5
    if strategy == "random":
        return float(rng.randint(1, 10))
    if strategy == "error":
        raise ValueError("Judge output could not be parsed and --invalid_reward=error was set.")
    raise ValueError("--invalid_reward must be a number, midpoint, random, or error.")


def flatten_completions(ds: Dataset, eos_token_id: int | None) -> dict[str, list[Any]]:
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

        for response, token_ids in zip(generated_text, generated_ids):
            response_text = completion_text(response)
            if token_ids is None:
                token_ids = []
            token_ids = list(token_ids)
            rows["query"].append(prompt_text)
            rows["response"].append(response_text)
            rows["generated_ids"].append(token_ids)
            rows["length_gen"].append(max(1, len(token_ids) if token_ids else len(response_text.split())))
            rows["end_with_eos"].append(True if eos_token_id is None or not token_ids else token_ids[-1] == eos_token_id)

    return rows


def label_rewards(args: argparse.Namespace) -> None:
    start = time.time()
    rng = random.Random(args.seed)

    task = parse_task_from_path(args.dataset_path)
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
    }
    if args.max_model_len > 0:
        llm_kwargs["max_model_len"] = args.max_model_len
    llm = LLM(**llm_kwargs)
    outputs = llm.generate(judge_prompts, sampling_params)
    judge_outputs = [output.outputs[0].text for output in outputs]

    rewards = []
    invalid = 0
    for judge_output in judge_outputs:
        reward = parse_reward(judge_output)
        if reward is None:
            invalid += 1
            reward = fill_invalid_reward(args.invalid_reward, rng)
        rewards.append(reward)

    output_dir = args.output_path or args.dataset_path.replace("completions", "rewards")
    reward_ds = Dataset.from_dict(
        {
            "query": flattened["query"],
            "response": flattened["response"],
            "rewards": rewards,
            "length_gen": flattened["length_gen"],
            "end_with_eos": flattened["end_with_eos"],
            "judge_output": judge_outputs,
        }
    )
    reward_ds.save_to_disk(output_dir)

    log_event(
        args.log_path,
        "reward_labeling",
        {
            "task": task,
            "judge_model": args.judge_model_name,
            "dataset_path": args.dataset_path,
            "output_dir": output_dir,
            "hours": (time.time() - start) / 3600,
            "num_samples": len(rewards),
            "invalid_rate": invalid / max(1, len(rewards)),
            "mean_reward": float(np.mean(rewards)) if rewards else float("nan"),
        },
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Add LLM-as-a-judge reward labels to generated completions.")
    parser.add_argument("--dataset_path", "-dp", type=str, required=True)
    parser.add_argument("--output_path", type=str, default="")
    parser.add_argument("--log_path", type=str, default="", help="Append structured pipeline logs to this JSONL file.")
    parser.add_argument("--judge_model_name", "--model_name", dest="judge_model_name", type=str, default="Qwen/Qwen2-72B-Instruct")
    parser.add_argument("--num_gpus", "--num_gpu", dest="num_gpus", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=64)
    parser.add_argument("--max_model_len", type=int, default=4096, help="Maximum vLLM judge context length; set <=0 for the model default.")
    parser.add_argument("--dtype", type=str, default="auto")
    parser.add_argument("--eos_token_id", type=int, default=None)
    parser.add_argument("--invalid_reward", type=str, default="midpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sanity_check", type=str_to_bool, nargs="?", const=True, default=False)
    parser.add_argument("--sanity_size", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    label_rewards(parse_args())
