# DAR: Dual-regularized Advantage Regression

Code for **[Unifying Stable Optimization and Reference Regularization in RLHF](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4290cccf23be59e42a575d026ccbeeb8-Abstract-Conference.html)**, **ICLR 2026**.

**Li He, Qiang Qu, He Zhao, Stephen Wan, Dadong Wang, Lina Yao, and Tongliang Liu.**

[Paper](https://proceedings.iclr.cc/paper_files/paper/2026/file/4290cccf23be59e42a575d026ccbeeb8-Paper-Conference.pdf) · [OpenReview](https://openreview.net/forum?id=QpqBqCTtW4) · [Citation](#citation)

DAR trains language models through supervised initialization followed by online
reward-weighted regression. This implementation supports helpfulness,
harmlessness, and summarization with LLM-based reward annotation.

## Install

Use **Linux x86_64, NVIDIA GPUs, and Python 3.12**. The single
[requirements.txt](requirements.txt) pins the core DAR stack, including
PyTorch `2.5.1`, vLLM `0.7.0`, and Transformers `4.51.3`.

```bash
conda create -n dar_clean python=3.12 -y
conda activate dar_clean
export PYTHONNOUSERSITE=1
conda env config vars set PYTHONNOUSERSITE=1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Install optional FlashAttention **after** the requirements:

```bash
MAX_JOBS=4 python -m pip install flash-attn==2.7.4.post1 --no-build-isolation --no-cache-dir
```

This requires a supported GPU (for example A100/H100), a C++ compiler, and a
CUDA toolkit matching PyTorch. See [GPU installation details](docs/training.md#gpu-installation).
SFT, policy generation, and DAR fall back to PyTorch SDPA when FlashAttention is
absent. Select SDPA explicitly with `ATTN_IMPLEMENTATION=sdpa` for runners or
`--attn_implementation sdpa` for Python entry points. The vLLM judge manages its
own attention backend.

## Train

Run commands from the repository root. The runners default to **2 GPUs**,
`Qwen/Qwen2-7B` for SFT, and `Qwen/Qwen2-72B-Instruct` for the reward judge.

```bash
# 1. Supervised initialization
bash scripts/run_sft_helpful.sh

# 2. Online DAR: generate responses → label rewards → update the policy
bash scripts/run_dar_helpful.sh
```

Helpfulness uses the public [HH-RLHF helpful-base dataset](https://huggingface.co/datasets/heli-stand/hh-rlhf-helpful-base-trl-style).
See the [training guide](docs/training.md#helpfulness-dataset) to rebuild it locally.

Other task runners:

| Task | SFT | DAR |
| --- | --- | --- |
| Harmlessness | `bash scripts/run_sft_harmless.sh` | `bash scripts/run_dar_harmless.sh` |
| Summarization | `bash scripts/run_sft_tldr.sh` | `bash scripts/run_dar_tldr.sh` |
| Helpfulness, Qwen2-0.5B | `bash scripts/run_sft_helpful_qwen2_0_5b.sh` | `bash scripts/run_dar_helpful_qwen2_0_5b.sh` |

Checkpoints and logs are saved under `runs/sft/` and `runs/dar/`. To start from
your own SFT checkpoint, set `MODEL_NAME`; `REF_MODEL_NAME` defaults to the same
checkpoint and remains fixed during DAR:

```bash
MODEL_NAME=runs/my-sft WORKING_DIR=runs/my-dar bash scripts/run_dar_helpful.sh
```

Runner settings can be overridden with environment variables, for example:

```bash
ATTN_IMPLEMENTATION=sdpa bash scripts/run_sft_helpful.sh
ATTN_IMPLEMENTATION=sdpa RESUME=true bash scripts/run_dar_helpful.sh
```

## Defaults

| Setting | Default |
| --- | --- |
| SFT learning rate / epochs | `5e-6` / `3` |
| DAR learning rate / dataset epochs | `1e-6` / **`1`** |
| Online collection batch | 512 responses from 128 prompts |
| Effective batch per optimizer update | 128 responses |
| Updates per full online batch | 4 |
| Responses per prompt | 4 |
| Per-GPU training batch | 4 |
| Reference / sampling regularization | `BETA_REF=0.005` / `BETA_MU=0.045` |
| Advantage normalization / weight clip | Enabled / `20` |
| Generation temperature | `0.9` |
| Judge output limit / temperature | 256 tokens / `0.0` |

For task datasets, sequence limits, batching, individual stage commands,
resuming, and logging, see the [training guide](docs/training.md).

## H100 smoke test

After installation, run `python scripts/smoke_h100.py`. It checks one H100 with
small models, a 512-response DAR batch, and checkpoint resume. Logs and a JSON
report are saved under `runs/smoke/`. See [options and expected results](docs/training.md#h100-smoke-test).

## Reward annotation

[reward_judge.py](reward_judge.py) preserves the original judge templates.
Rewards are on a 1–10 scale, with larger values better: helpfulness and TLDR
use the raw score; harmlessness uses `11 - raw_score`.

Ambiguous or invalid scores stop labeling by default. Each run saves the exact
prompts, judge outputs, parsed scores, reward conversions, and settings for
inspection. See [judge prompts and audit files](docs/training.md#judge-prompts-and-audit-files)
for fallback options and the reward dataset schema.

## Code

- [sft.py](sft.py): completion-only supervised fine-tuning.
- [dar.py](dar.py): DAR objective and policy training.
- [generate_completions.py](generate_completions.py) and [reward_labeling.py](reward_labeling.py): response generation and vLLM reward labeling.
- [scripts/](scripts/): task runners; [paper/](paper/): publication links.

## Citation

```bibtex
@inproceedings{he2026unifying,
  title     = {Unifying Stable Optimization and Reference Regularization in {RLHF}},
  author    = {Li He and Qiang Qu and He Zhao and Stephen Wan and Dadong Wang and Lina Yao and Tongliang Liu},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2026},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2026/hash/4290cccf23be59e42a575d026ccbeeb8-Abstract-Conference.html}
}
```

Machine-readable metadata: [CITATION.cff](CITATION.cff).

## License

Code: [Apache-2.0](LICENSE). [NOTICE](NOTICE) credits Hugging Face TRL.
Model weights and datasets retain their respective licenses.
