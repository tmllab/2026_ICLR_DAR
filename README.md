# Direct Advantage Regularization

This repository contains a clean implementation of Direct Advantage Regularization (DAR) with LLM-as-a-judge reward labeling. Baseline method implementations and cluster sweep scripts have been removed so the release focuses on the paper method.

## Repository Layout

- `sft.py`: standalone supervised fine-tuning trainer used to initialize DAR.
- `dar.py`: standalone DAR training objective, implemented as weighted SFT on self-generated responses.
- `generate_completions.py`: online candidate response generation.
- `reward_judge.py`: reward-judge prompt templates and scalar reward parser.
- `reward_labeling.py`: vLLM-based LLM-as-a-judge reward labeling.
- `scripts/run_sft.sh`: task-selectable SFT runner, with helpful/harmless/TLDR wrappers and a Qwen2-0.5B helpful wrapper.
- `scripts/run_dar_pipeline.sh`: minimal single-node online DAR loop, with helpful/harmless/TLDR wrappers and a Qwen2-0.5B helpful wrapper.
- `paper/`: place the accepted/camera-ready paper PDF here before publishing.

## Install

```bash
conda create -n dar_clean python=3.12 -y
conda activate dar_clean
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The reported experiments use GPU inference/training. `flash-attn` and `vllm`
may need to be installed with versions matching your CUDA and PyTorch stack.

## Full Training Procedure

The full procedure starts with supervised fine-tuning (SFT), then runs online
DAR from that SFT checkpoint. If you already have an SFT checkpoint, skip this
stage and point `MODEL_NAME` and `REF_MODEL_NAME` in the DAR script to it.

The SFT trainer mirrors the completion-only setup from Hugging Face TRL's
`SFTTrainer`, but is implemented locally so `trl` is not a dependency.
For helpful and harmless, SFT uses only the `chosen` response from the
preference dataset and ignores `rejected`. For TLDR, SFT uses the separate
demonstration dataset `trl-internal-testing/tldr-preference-sft-trl-style`.
Prompt tokens are always masked, so the SFT loss is computed only on the
assistant demonstration/chosen response.

In the SFT scripts, `MODEL_NAME` is the base model to fine-tune. The default is
`Qwen/Qwen2-7B`, the base checkpoint, not an Instruct or previously fine-tuned
checkpoint. By default the SFT outputs are written to
`runs/sft/helpful-base`, `runs/sft/harmless-base`, and `runs/sft/tldr`. SFT uses
`SFT_MAX_LENGTH=1024` by default. The scripts default to `NUM_GPUS=2` and
`GLOBAL_BATCH_SIZE=128`; SFT uses `SFT_BATCH_SIZE=4` per GPU and derives
gradient accumulation from the global batch size unless
`SFT_GRADIENT_ACCUMULATION_STEPS` is set.

Helpful SFT:

```bash
bash scripts/run_sft_helpful.sh
```

Helpful SFT from the smaller Qwen2-0.5B base model:

```bash
bash scripts/run_sft_helpful_qwen2_0_5b.sh
```

Harmless SFT:

```bash
bash scripts/run_sft_harmless.sh
```

TLDR SFT:

```bash
bash scripts/run_sft_tldr.sh
```

All SFT defaults can be overridden with environment variables, for example:

```bash
TASK=helpful \
MODEL_NAME=Qwen/Qwen2-7B \
SFT_EPOCHS=3 \
SFT_LR=1e-5 \
OUTPUT_DIR=runs/sft/helpful-base \
GLOBAL_BATCH_SIZE=128 \
bash scripts/run_sft.sh
```

SFT logs are appended to `OUTPUT_DIR/logs/sft.jsonl` by default.

## Online DAR Pipeline

After SFT, DAR alternates among three steps:

1. Generate candidate responses from the current policy.
2. Label each response with a scalar reward using an LLM-as-a-judge.
3. Train the next policy checkpoint with the DAR weighted SFT objective.

Example:

```bash
python generate_completions.py \
  --dataset_name trl-internal-testing/hh-rlhf-helpful-base-trl-style \
  --model_name runs/sft/helpful-base \
  --working_dir runs/dar/helpful-base \
  --checkpoint 0 \
  --train_size 32 \
  --train_n_shot 4 \
  --max_prompt_length 256 \
  --max_new_tokens 256

python reward_labeling.py \
  --dataset_path runs/dar/helpful-base/checkpoint-0/completions \
  --judge_model_name Qwen/Qwen2-72B-Instruct \
  --num_gpus 2

accelerate launch --num_processes 2 dar.py \
  --model_name runs/sft/helpful-base \
  --ref_model_name runs/sft/helpful-base \
  --working_path runs/dar/helpful-base \
  --checkpoint 0 \
  --pdtbs 4 \
  --gradient_accumulation_steps 16 \
  --lr 1e-6 \
  --max_length 512 \
  --max_prompt_length 256 \
  --max_completion_length 256 \
  --beta_ref 0.005 \
  --beta_mu 0.045 \
  --n_shot 4 \
  --weight_clip 20
```

For looped task runs, call one of:

```bash
NUM_EPOCHS=1 bash scripts/run_dar_helpful.sh
NUM_EPOCHS=1 bash scripts/run_dar_harmless.sh
NUM_EPOCHS=1 bash scripts/run_dar_tldr.sh
```

To run helpful DAR from the Qwen2-0.5B helpful SFT checkpoint:

```bash
NUM_EPOCHS=1 bash scripts/run_dar_helpful_qwen2_0_5b.sh
```

The reward-labeling prompt is inferred from the run path, so keep one of
`helpful`, `harmless`, or `tldr` in `WORKING_DIR`.

The helpful and harmless DAR scripts use `MAX_LENGTH=512`,
`MAX_PROMPT_LENGTH=256`, and `MAX_RESPONSE_LENGTH=256`. The TLDR script uses
`MAX_LENGTH=512`, `MAX_PROMPT_LENGTH=448`, and `MAX_RESPONSE_LENGTH=64`.
`MAX_RESPONSE_LENGTH` is used both as the generation `max_new_tokens` and as the
training completion truncation length.

The DAR pipeline defaults to `NUM_GPUS=2` and `GLOBAL_BATCH_SIZE=128`.
`ONLINE_BATCH_SIZE` controls the online/global training batch size and defaults
to `GLOBAL_BATCH_SIZE`.
Reward labeling uses `JUDGE_MAX_MODEL_LEN=4096` by default to avoid reserving a
full long-context KV cache for short judge prompts. Set `JUDGE_MAX_MODEL_LEN=0`
to use the judge model's default context length.

The equivalent explicit commands are:

Helpful:

```bash
MODEL_NAME=runs/sft/helpful-base \
REF_MODEL_NAME=runs/sft/helpful-base \
DATASET_NAME=trl-internal-testing/hh-rlhf-helpful-base-trl-style \
WORKING_DIR=runs/dar/helpful-base \
JUDGE_MODEL_NAME=Qwen/Qwen2-72B-Instruct \
NUM_EPOCHS=1 \
ONLINE_BATCH_SIZE=128 \
N_SHOT=4 \
MAX_LENGTH=512 \
MAX_PROMPT_LENGTH=256 \
MAX_RESPONSE_LENGTH=256 \
bash scripts/run_dar_pipeline.sh
```

Harmless:

```bash
MODEL_NAME=runs/sft/harmless-base \
REF_MODEL_NAME=runs/sft/harmless-base \
DATASET_NAME=heli-stand/hh-rlhf-harmless-base-trl-style \
WORKING_DIR=runs/dar/harmless-base \
JUDGE_MODEL_NAME=Qwen/Qwen2-72B-Instruct \
NUM_EPOCHS=1 \
ONLINE_BATCH_SIZE=128 \
N_SHOT=4 \
MAX_LENGTH=512 \
MAX_PROMPT_LENGTH=256 \
MAX_RESPONSE_LENGTH=256 \
bash scripts/run_dar_pipeline.sh
```

TLDR:

```bash
MODEL_NAME=runs/sft/tldr \
REF_MODEL_NAME=runs/sft/tldr \
DATASET_NAME=trl-internal-testing/tldr-preference-trl-style \
WORKING_DIR=runs/dar/tldr \
JUDGE_MODEL_NAME=Qwen/Qwen2-72B-Instruct \
NUM_EPOCHS=1 \
ONLINE_BATCH_SIZE=128 \
N_SHOT=4 \
MAX_LENGTH=512 \
MAX_PROMPT_LENGTH=448 \
MAX_RESPONSE_LENGTH=64 \
bash scripts/run_dar_pipeline.sh
```

Pipeline stage logs are appended as JSONL to `WORKING_DIR/logs/pipeline.jsonl`
by default, including Trainer loss/metric records from each DAR update. Set
`LOG_PATH=/path/to/pipeline.jsonl` to write them elsewhere.

TensorBoard logging is disabled by default to keep the pipeline log as the
single source of truth. To enable it, set `REPORT_TO=tensorboard`; all
checkpoint updates write to `WORKING_DIR/logs/tensorboard` unless `LOGGING_DIR`
is set, and their steps are offset by the pipeline sample count so curves
continue across checkpoints.

The loop is controlled by dataset epochs rather than a fixed max-step count.
`NUM_EPOCHS=1` means one sequential pass over the train split, with
`ONLINE_BATCH_SIZE / N_SHOT` prompts generated per online iteration:

```bash
NUM_EPOCHS=3 bash scripts/run_dar_pipeline.sh
```

Sequence truncation is explicit. Set `MAX_LENGTH` for the total
prompt+completion length, `MAX_PROMPT_LENGTH` for prompt truncation, and
`MAX_RESPONSE_LENGTH` for generated/training response truncation:

```bash
MAX_LENGTH=512 MAX_PROMPT_LENGTH=256 MAX_RESPONSE_LENGTH=256 bash scripts/run_dar_pipeline.sh
```

To resume an interrupted loop, set `RESUME=true`. The script scans `WORKING_DIR`
for the highest `checkpoint-*` directory that contains model weights plus
`optimizer.pt` and `scheduler.pt`, then starts the next generate-label-train
cycle from that checkpoint:

```bash
RESUME=true bash scripts/run_dar_pipeline.sh
```

You can also resume from a known checkpoint explicitly:

```bash
START_CHECKPOINT=512 bash scripts/run_dar_pipeline.sh
```

## Reward Dataset Schema

`reward_labeling.py` writes a Hugging Face dataset to `.../rewards` with:

- `query`: user prompt text.
- `response`: generated response text.
- `rewards`: scalar LLM-judge reward.
- `length_gen`: generated token count, used for optional length normalization.
- `end_with_eos`: whether the response ended with EOS.
- `judge_output`: raw judge response for auditability.

Rows sampled for the same prompt should remain contiguous because `dar.py` estimates a per-prompt value baseline over each `--n_shot` group.
