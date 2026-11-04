#!/usr/bin/env python3
"""Run a small, real CUDA/vLLM SFT → DAR → resume smoke test on H100."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import sysconfig
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PAIRS = [
    ("Why is the sky blue?", "Air scatters blue sunlight more strongly than red sunlight."),
    ("How can I save water at home?", "Fix leaks, take shorter showers, and turn off taps when unused."),
    ("What is a prime number?", "A prime is an integer greater than one with exactly two positive divisors."),
    ("Suggest a simple way to organize a busy day.", "List your tasks, prioritize them, and schedule short breaks."),
    ("How do plants obtain energy?", "Plants use sunlight to turn water and carbon dioxide into sugars."),
    ("Explain gravity in one sentence.", "Gravity is the attraction between objects with mass."),
    ("How can I make a strong password?", "Use a long unique passphrase and store it in a password manager."),
    ("What makes feedback useful?", "Useful feedback is specific, respectful, and suggests an actionable improvement."),
]


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def events(path, stage):
    return [row for line in Path(path).read_text().splitlines()
            if (row := json.loads(line))["stage"] == stage]


def preflight(config, work):
    """Run in a child process so CUDA contexts are released before model loading."""
    import site
    from importlib.metadata import version

    import torch
    from packaging.requirements import Requirement
    from utils import resolve_attention_implementation

    require(platform.system() == "Linux", "This smoke test requires Linux and NVIDIA H100 GPUs.")
    versions = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        dependency = Requirement(line)
        installed = version(dependency.name)
        versions[dependency.name] = installed
        require(dependency.specifier.contains(installed),
                f"{dependency.name} {installed} does not match {dependency.specifier}; install requirements.txt.")
    # Record important transitive versions without pinning them a second time.
    for name in ("huggingface-hub", "tokenizers", "safetensors", "torchvision", "xformers"):
        versions[name] = version(name)
    # Import the binary data stack before starting GPU training. Package metadata
    # alone does not detect an Arrow wheel built for a different NumPy ABI.
    import numpy as np
    import pyarrow as pa
    from datasets import Dataset

    sample = Dataset(pa.table({"value": np.array([1, 2], dtype=np.int64)}))
    require(sample[0]["value"] == 1, "NumPy/PyArrow/datasets interoperability check failed.")
    require(torch.cuda.is_available(), "CUDA is unavailable in this Python environment.")
    require(torch.cuda.device_count() >= config["num_gpus"], "Fewer visible GPUs than --num_gpus.")
    backend = resolve_attention_implementation(config["attn_implementation"])
    require(not config["require_flash_attention"] or backend == "flash_attention_2",
            "--require_flash_attention was set, but FlashAttention-2 is unavailable.")
    devices = []
    for index in range(config["num_gpus"]):
        properties = torch.cuda.get_device_properties(index)
        require("H100" in properties.name, f"GPU {index} is {properties.name}, expected an H100.")
        with torch.cuda.device(index):
            require(torch.cuda.is_bf16_supported(), f"GPU {index} cannot use bfloat16.")
            q = torch.randn(1, 16, 2, 32, device=f"cuda:{index}", dtype=torch.bfloat16)
            sdpa = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2), q.transpose(1, 2), q.transpose(1, 2), is_causal=True)
            require(torch.isfinite(sdpa).all().item(), "SDPA produced non-finite values.")
            if backend == "flash_attention_2":
                from flash_attn import flash_attn_func
                require(torch.isfinite(flash_attn_func(q, q, q, causal=True)).all().item(),
                        "FlashAttention produced non-finite values.")
            torch.cuda.synchronize(index)
        devices.append({"name": properties.name, "memory_gib": properties.total_memory / 2**30})
    import vllm
    import xformers.ops

    write_json(work / "environment.json", {
        "python": sys.version, "packages": versions, "torch_cuda": torch.version.cuda,
        "devices": devices, "requested_attention": config["attn_implementation"],
        "resolved_attention": backend, "flash_attention_exercised": backend == "flash_attention_2",
        "resume_attention": "sdpa", "vllm": vllm.__version__,
        "data_stack_verified": True,
        "user_site_enabled": site.ENABLE_USER_SITE,
        "python_prefix": sys.prefix,
    })


def prepare_data(work):
    """Use small synthetic helpfulness fixtures; no research dataset is altered."""
    for name, size in [("sft-data", 128), ("prompt-data", 161)]:
        directory = work / name
        directory.mkdir()
        with (directory / "train.jsonl").open("w") as handle:
            for index in range(size):
                prompt, chosen = PAIRS[index % len(PAIRS)]
                prefix = "Background context. " * 100 if index == 0 else ""
                row = {"prompt": f"Example {index}: {prefix}{prompt}"}
                if name == "sft-data":
                    row["chosen"] = chosen
                handle.write(json.dumps(row) + "\n")


def weight_digest(directory):
    import torch
    from safetensors import safe_open

    shards = sorted(Path(directory).glob("model*.safetensors"))
    require(bool(shards), f"No model weights found in {directory}.")
    digest = hashlib.sha256()
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for name in sorted(handle.keys()):
                tensor = handle.get_tensor(name)
                require(not tensor.is_floating_point() or torch.isfinite(tensor).all().item(),
                        f"Non-finite saved model weights: {name}.")
                digest.update(name.encode())
                digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def verify_batch(config, work, checkpoint, count, offset):
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    from dar import tokenize_rewards_dataset
    from reward_judge import PROMPTS, build_reward_prompt

    directory = work / "dar" / f"checkpoint-{checkpoint}"
    completions = load_from_disk(str(directory / "completions"))
    rewards = load_from_disk(str(directory / "rewards"))
    metadata = read_json(directory / "rewards" / "judge_metadata.json")
    require(len(completions) == count // 4 and len(rewards) == count, "Unexpected response count.")
    require(metadata["num_invalid"] == 0 and metadata["task"] == "helpful", "Invalid judge scores or task.")
    require(metadata["prompt_sha256"] == hashlib.sha256(PROMPTS["helpful"].encode()).hexdigest(),
            "Judge template hash does not match the release.")
    tokenizer = AutoTokenizer.from_pretrained(str(work / "sft"))
    tokenized = tokenize_rewards_dataset(rewards, tokenizer, config["max_prompt_length"],
                                         config["max_response_length"])
    prompts = [json.loads(line)["prompt"] for line in (work / "prompt-data/train.jsonl").read_text().splitlines()]
    for group, row in enumerate(completions):
        require(row["prompt"][0]["content"] == prompts[offset + group], "Generation resumed at the wrong prompt.")
        require(len(row["generated_ids"]) == 4, "Incorrect responses per prompt.")
        for shot, ids in enumerate(row["generated_ids"]):
            position = group * 4 + shot
            reward = rewards[position]
            require(row["end_with_eos"][shot] == (bool(ids) and ids[-1] == tokenizer.eos_token_id),
                    "EOS metadata does not match generated IDs.")
            require(reward["end_with_eos"] == row["end_with_eos"][shot], "Labeling changed EOS metadata.")
            require(tokenized[position]["prompt_input_ids"] == row["input_ids"], "Generation/DAR prompts differ.")
            require(reward["judge_valid"] and 1 <= reward["rewards"] <= 10
                    and reward["rewards"] == reward["raw_judge_score"], "Invalid helpfulness reward conversion.")
            require(reward["judge_prompt"] == build_reward_prompt("helpful", reward["query"], reward["response"]),
                    "Saved judge prompt differs from the original template.")
    return {"responses": count, "invalid_scores": metadata["num_invalid"], "prompt_offset": offset}


def verify_checkpoint(work, count, updates):
    import torch

    directory = work / "dar" / f"checkpoint-{count}"
    optimizer = torch.load(directory / "optimizer.pt", map_location="cpu", weights_only=True)
    scheduler = torch.load(directory / "scheduler.pt", map_location="cpu", weights_only=True)
    steps = {int(state["step"]) for state in optimizer["state"].values()}
    require(steps == {updates}, f"Optimizer steps are {steps}, expected {updates}.")
    require(scheduler["last_epoch"] == updates, f"Scheduler did not reach update {updates}.")
    return {"optimizer_steps": updates, "scheduler_steps": scheduler["last_epoch"],
            "weights_sha256": weight_digest(directory)}


def verify(config, work, final):
    environment = read_json(work / "environment.json")
    summaries = events(work / "dar/pipeline.jsonl", "train")
    expected = [(0, 512, 4, environment["resolved_attention"])]
    if final:
        expected.append((512, 128, 1, "sdpa"))
    require(len(summaries) == len(expected), "Unexpected number of DAR training stages.")
    for summary, (checkpoint, count, updates, backend) in zip(summaries, expected):
        require((summary["checkpoint"], summary["num_samples"], summary["optimizer_updates"],
                 summary["global_batch_size"], summary["attn_implementation"])
                == (checkpoint, count, updates, 128, backend), "DAR updates/batches/backend do not match.")
    for row in events(work / "dar/pipeline.jsonl", "train_log"):
        if "loss" in row:
            require(math.isfinite(row["loss"]), "DAR loss is non-finite.")
    if not final:
        sft = events(work / "sft.jsonl", "sft")
        require(len(sft) == 1 and sft[0]["num_train_samples"] == 128, "SFT did not finish 128 examples.")
        require(sft[0]["attn_implementation"] == environment["resolved_attention"], "Unexpected SFT backend.")
        sft_logs = events(work / "sft.jsonl", "sft_log")
        require(any(row["trainer_global_step"] == 1 for row in sft_logs),
                "SFT did not perform an optimizer update.")
        require(any("loss" in row for row in sft_logs)
                and all(math.isfinite(row["loss"]) for row in sft_logs if "loss" in row),
                "SFT loss is missing or non-finite.")
        result = verify_checkpoint(work, 512, 4)
        result["batch"] = verify_batch(config, work, 0, 512, 0)
        require(result["weights_sha256"] != weight_digest(work / "sft"), "DAR did not change policy weights.")
        write_json(work / "first-check.json", result)
    else:
        result = verify_checkpoint(work, 640, 5)
        result["batch"] = verify_batch(config, work, 512, 128, 128)
        require(not (work / "dar/checkpoint-640/completions").exists(),
                "The incomplete final online batch should be dropped before generation.")
        require(result["weights_sha256"] != read_json(work / "first-check.json")["weights_sha256"],
                "Resumed DAR did not change policy weights.")
        write_json(work / "resume-check.json", result)


def run(config, work):
    report = {"status": "running", "config": config, "stages": []}
    environment = os.environ.copy()
    environment["PYTHONUNBUFFERED"] = "1"
    environment["PYTHONNOUSERSITE"] = "1"
    # Respect scheduler GPU assignments, and restrict every subprocess to the same GPUs.
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    environment["CUDA_VISIBLE_DEVICES"] = ",".join(
        visible.split(",")[:config["num_gpus"]] if visible is not None
        else [str(index) for index in range(config["num_gpus"])])

    def stage(name, command, overrides=None):
        record = {"name": name, "status": "running", "command": list(map(str, command)),
                  "log": str(work / f"{name}.log")}
        report["stages"].append(record)
        write_json(work / "report.json", report)
        print(f"[{name}] {record['log']}", flush=True)
        start = time.monotonic()
        with Path(record["log"]).open("w") as handle:
            result = subprocess.run(record["command"], cwd=ROOT, env={**environment, **(overrides or {})},
                                    stdout=handle, stderr=subprocess.STDOUT)
        record.update(seconds=round(time.monotonic() - start, 2), returncode=result.returncode,
                      status="passed" if result.returncode == 0 else "failed")
        write_json(work / "report.json", report)
        require(result.returncode == 0, f"{name} failed; inspect {record['log']}.")

    def worker(name):
        stage(name, [sys.executable, __file__, "--work_dir", work, "--_worker", name])

    try:
        worker("preflight")
        stage("pip-check", [sys.executable, "-m", "pip", "check"])
        worker("prepare")
        accelerator = Path(sysconfig.get_path("scripts")) / "accelerate"
        require(accelerator.is_file(), "The active Python environment has no accelerate executable.")
        launch = [accelerator, "launch", "--num_processes", str(config["num_gpus"]),
                  "--num_machines", "1", "--mixed_precision", "no", "--dynamo_backend", "no"]
        if config["num_gpus"] > 1:
            launch.append("--multi_gpu")
        attention = config["attn_implementation"]
        lengths = ["--max_prompt_length", str(config["max_prompt_length"]),
                   "--max_completion_length", str(config["max_response_length"]),
                   "--max_length", str(config["max_prompt_length"] + config["max_response_length"])]
        stage("sft", [*launch, ROOT / "sft.py", "--model_name", config["model_name"],
                      "--dataset_name", work / "sft-data", "--dataset_eval_split", "",
                      "--output_dir", work / "sft", "--num_train_epochs", "1",
                      "--pdtbs", "4", "--global_batch_size", "128", "--lr", "5e-6",
                      "--torch_dtype", "bfloat16",
                      *lengths, "--save_strategy", "no", "--logging_steps", "1", "--report_to", "none",
                      "--seed", str(config["seed"]), "--attn_implementation", attention,
                      "--log_path", work / "sft.jsonl"])
        stage("generate", [sys.executable, ROOT / "generate_completions.py",
                           "--dataset_name", work / "prompt-data", "--model_name", work / "sft",
                           "--working_dir", work / "dar", "--train_size", "128", "--train_n_shot", "4",
                           "--prompt_offset", "0", "--max_prompt_length", str(config["max_prompt_length"]),
                           "--max_new_tokens", str(config["max_response_length"]),
                           "--temperature", "0.9",
                           "--attn_implementation", attention, "--seed", str(config["seed"]),
                           "--log_path", work / "dar/pipeline.jsonl"])
        stage("judge", [sys.executable, ROOT / "reward_labeling.py",
                        "--dataset_path", work / "dar/checkpoint-0/completions", "--task", "helpful",
                        "--judge_model_name", config["judge_model_name"], "--num_gpus", str(config["num_gpus"]),
                        "--invalid_reward", "error", "--max_tokens", "256", "--max_model_len", "4096",
                        "--seed", str(config["seed"]), "--log_path", work / "dar/pipeline.jsonl"])
        stage("dar", [*launch, ROOT / "dar.py", "--model_name", work / "sft",
                      "--ref_model_name", work / "sft", "--working_path", work / "dar",
                      "--pdtbs", "4", "--global_batch_size", "128", *lengths,
                      "--lr", "1e-6", "--beta_ref", "0.005", "--beta_mu", "0.045",
                      "--n_shot", "4", "--adv_norm", "true", "--weight_clip", "20",
                      "--total_online_steps", "640", "--attn_implementation", attention,
                      "--seed", str(config["seed"]), "--log_path", work / "dar/pipeline.jsonl"])
        worker("verify-first")
        resume = {"PYTHON": sys.executable, "ACCELERATE": str(accelerator), "TASK": "helpful",
                  "MODEL_NAME": str(work / "sft"), "REF_MODEL_NAME": str(work / "sft"),
                  "DATASET_NAME": str(work / "prompt-data"), "WORKING_DIR": str(work / "dar"),
                  "LOG_PATH": str(work / "dar/pipeline.jsonl"), "NUM_GPUS": str(config["num_gpus"]),
                  "NUM_EPOCHS": "1", "RESUME": "true", "START_CHECKPOINT": "0", "N_SHOT": "4",
                  "ONLINE_BATCH_SIZE": "128", "GLOBAL_BATCH_SIZE": "128", "DAR_BATCH_SIZE": "4",
                  "LR": "1e-6", "BETA_REF": "0.005", "BETA_MU": "0.045", "WEIGHT_CLIP": "20",
                  "ADV_NORM": "true", "TEMPERATURE": "0.9", "REPORT_TO": "none",
                  "JUDGE_MODEL_NAME": config["judge_model_name"], "JUDGE_MODEL_REVISION": "",
                  "JUDGE_MAX_MODEL_LEN": "4096", "JUDGE_MAX_TOKENS": "256", "INVALID_REWARD": "error",
                  "MAX_LENGTH": str(config["max_prompt_length"] + config["max_response_length"]),
                  "MAX_PROMPT_LENGTH": str(config["max_prompt_length"]),
                  "MAX_RESPONSE_LENGTH": str(config["max_response_length"]),
                  "ATTN_IMPLEMENTATION": "sdpa", "SEED": str(config["seed"])}
        stage("resume", ["bash", ROOT / "scripts/run_dar_pipeline.sh"], resume)
        stage("resume-complete", ["bash", ROOT / "scripts/run_dar_pipeline.sh"], resume)
        worker("verify-final")
        report.update(status="passed", environment=read_json(work / "environment.json"),
                      first_batch=read_json(work / "first-check.json"),
                      resumed_batch=read_json(work / "resume-check.json"))
    except BaseException as error:
        message = str(error) or type(error).__name__
        if report["stages"] and report["stages"][-1]["status"] == "running":
            report["stages"][-1].update(status="failed", error=message)
        report.update(status="failed", error=message)
        raise
    finally:
        write_json(work / "report.json", report)
    print(f"PASS: 512 responses → 4 updates; resume adds 128 responses → 1 update; final incomplete batch dropped.\nReport: {work / 'report.json'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work_dir", type=Path, help="New output directory; existing paths are never overwritten.")
    parser.add_argument("--model_name", default="Qwen/Qwen2-0.5B")
    parser.add_argument("--judge_model_name", default="Qwen/Qwen2-7B-Instruct")
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--max_prompt_length", type=int, default=64)
    parser.add_argument("--max_response_length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--attn_implementation", choices=["flash_attention_2", "sdpa"], default="flash_attention_2")
    parser.add_argument("--require_flash_attention", action="store_true", help="Fail if FlashAttention cannot be exercised.")
    parser.add_argument("--_worker", choices=["preflight", "prepare", "verify-first", "verify-final"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._worker:
        config = read_json(args.work_dir / "config.json")
        if args._worker == "preflight":
            preflight(config, args.work_dir)
        elif args._worker == "prepare":
            prepare_data(args.work_dir)
        else:
            verify(config, args.work_dir, final=args._worker == "verify-final")
        return
    if args.num_gpus <= 0 or 128 % (4 * args.num_gpus):
        parser.error("--num_gpus must be positive and 4 * num_gpus must divide 128.")
    if min(args.max_prompt_length, args.max_response_length) <= 0:
        parser.error("Sequence lengths must be positive.")
    if args.require_flash_attention and args.attn_implementation != "flash_attention_2":
        parser.error("--require_flash_attention requires --attn_implementation flash_attention_2.")
    work = (args.work_dir or ROOT / "runs/smoke" / datetime.now(timezone.utc).strftime("h100-%Y%m%dT%H%M%SZ")).resolve()
    work.mkdir(parents=True, exist_ok=False)
    config = {key: value for key, value in vars(args).items() if key not in {"work_dir", "_worker"}}
    write_json(work / "config.json", config)
    run(config, work)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, FileExistsError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        sys.exit(1)
