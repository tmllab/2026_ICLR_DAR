#!/usr/bin/env python3
"""Rebuild HH helpful-base in the format consumed by DAR's SFT/online runners.

Conversion follows the author's anthropic_hh.py, including the first-turn prompt:
https://huggingface.co/datasets/heli-stand/hh-rlhf-harmless-base-trl-style/blob/main/anthropic_hh.py
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, get_token


SOURCE = "Anthropic/hh-rlhf"
SUBSET = "helpful-base"
DEFAULT_REPO = "heli-stand/hh-rlhf-helpful-base-trl-style"
CONVERTER_SOURCE = "https://huggingface.co/datasets/heli-stand/hh-rlhf-harmless-base-trl-style/blob/main/anthropic_hh.py"


def extract_dialogue(input_text: str) -> list[dict[str, str]]:
    """Preserve the original converter's role parsing and paragraph handling."""
    dialogue = []
    for line in input_text.strip().split("\n\n"):
        if line.startswith("Human:"):
            role = "user"
            content = line.replace("Human: ", "").strip()
        elif line.startswith("Assistant:"):
            role = "assistant"
            content = line.replace("Assistant: ", "").strip()
        else:
            dialogue[-1]["content"] += "\n\n" + line.strip()
            continue
        dialogue.append({"role": role, "content": content})
    return dialogue


def convert_row(row):
    chosen = extract_dialogue(row["chosen"])
    rejected = extract_dialogue(row["rejected"])
    return {"chosen": chosen, "rejected": rejected, "prompt": chosen[0]["content"]}


def validate_dataset(dataset):
    if set(dataset) != {"train", "test"}:
        raise ValueError("Expected the original train and test splits.")
    for split, rows in dataset.items():
        if not len(rows) or set(rows.column_names) != {"prompt", "chosen", "rejected"}:
            raise ValueError(f"Unexpected schema or empty split: {split}")
        for index, row in enumerate(rows):
            for field in ("chosen", "rejected"):
                messages = row[field]
                if not messages or any(message["role"] not in {"user", "assistant"}
                                       or not isinstance(message["content"], str) for message in messages):
                    raise ValueError(f"Invalid {field} conversation in {split} row {index}.")
            if row["chosen"][0]["role"] != "user" or row["prompt"] != row["chosen"][0]["content"]:
                raise ValueError(f"First-turn prompt mismatch in {split} row {index}.")


def prepare_dataset(output_dir: Path, source_revision: str = "main", num_proc: int = 1, cache_dir=None):
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}; choose a new directory.")
    api = HfApi()
    info = api.dataset_info(SOURCE, revision=source_revision, token=False)
    revision = info.sha
    card = info.card_data.to_dict() if info.card_data is not None else {}
    license_name = card.get("license")
    if not isinstance(license_name, str) or not license_name:
        raise ValueError("The source dataset must declare a license before preparing a public copy.")
    raw = load_dataset(SOURCE, data_dir=SUBSET, revision=revision, token=False, cache_dir=cache_dir)
    converted = raw.map(convert_row, num_proc=num_proc, load_from_cache_file=False, desc="Convert HH helpful-base")
    for split in raw:
        if len(converted[split]) != len(raw[split]):
            raise ValueError(f"Conversion changed the number of rows in {split}.")
    validate_dataset(converted)

    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True)
    for split in ("train", "test"):
        converted[split].to_parquet(str(data_dir / f"{split}.parquet"))
    shutil.copy2(__file__, output_dir / "prepare_helpful_dataset.py")
    readme = f"""---
license: {license_name}
language:
- en
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: test
    path: data/test.parquet
---

# HH-RLHF Helpful Base in TRL format

The `helpful-base` subset of [Anthropic/hh-rlhf](https://huggingface.co/datasets/{SOURCE}),
converted for DAR's supervised initialization and online helpfulness training.
The source data retains its {license_name.upper()} license.

| Split | Rows |
| --- | ---: |
| train | {len(converted['train'])} |
| test | {len(converted['test'])} |

- `chosen` and `rejected`: complete lists of `role`/`content` messages.
- `prompt`: the first user message, `chosen[0]["content"]`.
- Original split membership and row order are preserved; no rows are filtered.

Conversion follows [the author's original converter]({CONVERTER_SOURCE}).
Source dataset revision: `{revision}`.

To reproduce, install the DAR requirements and run the included script:

```bash
python prepare_helpful_dataset.py --source_revision {revision} --output_dir cache/hh-helpful-rebuilt
```

Local conversion needs no Hugging Face login. Publishing requires an explicit
`--push_to_hub --repo_id OWNER/DATASET` and an authenticated write token.
"""
    (output_dir / "README.md").write_text(readme)
    print(f"Prepared train={len(converted['train'])}, test={len(converted['test'])}: {output_dir}", flush=True)
    return converted, revision


def publish_dataset(output_dir: Path, repo_id: str):
    if not get_token():
        raise RuntimeError("Publishing requires a local Hugging Face write login; run huggingface-cli login.")
    api = HfApi()
    account = api.whoami()["name"]
    print(f"Publishing {repo_id} as {account}", flush=True)
    # This creates a new repository; an existing dataset is never overwritten.
    api.create_repo(repo_id, repo_type="dataset", private=False, exist_ok=False)
    commit = api.upload_folder(
        repo_id=repo_id, repo_type="dataset", folder_path=output_dir,
        allow_patterns=["data/*.parquet", "README.md", "prepare_helpful_dataset.py"],
        commit_message="Publish reproducible HH helpful-base dataset for DAR",
    )
    print(f"Published: https://huggingface.co/datasets/{repo_id}\nCommit: {commit.oid}", flush=True)
    return commit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=Path("cache/hh-rlhf-helpful-base-trl-style"))
    parser.add_argument("--source_revision", default="main")
    parser.add_argument("--num_proc", type=int, default=1)
    parser.add_argument("--cache_dir", type=str)
    parser.add_argument("--push_to_hub", action="store_true")
    parser.add_argument("--repo_id", default=DEFAULT_REPO)
    args = parser.parse_args()
    if args.num_proc <= 0:
        parser.error("--num_proc must be positive.")
    output_dir = args.output_dir.resolve()
    prepare_dataset(output_dir, args.source_revision, args.num_proc, args.cache_dir)
    if args.push_to_hub:
        publish_dataset(output_dir, args.repo_id)


if __name__ == "__main__":
    main()
