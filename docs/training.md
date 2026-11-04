# Training guide

Start with the [installation and quick start](../README.md). Run all commands
below from the repository root; settings describe the supplied task runners.

## Tasks and supervised initialization

SFT starts from the **base** `Qwen/Qwen2-7B` checkpoint. Helpful and harmless
training use the chosen response and ignore the rejected response. TLDR uses a
separate demonstration dataset. Prompt labels are masked, so loss applies only
to the assistant response. The local trainer follows TRL's completion-only SFT
setup without a `trl` dependency; see [NOTICE](../NOTICE).

| Task | SFT dataset | DAR dataset |
| --- | --- | --- |
| Helpful | `heli-stand/hh-rlhf-helpful-base-trl-style` | Same as SFT |
| Harmless | `heli-stand/hh-rlhf-harmless-base-trl-style` | Same as SFT |
| TLDR | `trl-internal-testing/tldr-preference-sft-trl-style` | `trl-internal-testing/tldr-preference-trl-style` |

The task wrappers use SFT outputs `runs/sft/helpful-base`,
`runs/sft/harmless-base`, and `runs/sft/tldr`. DAR outputs use the same suffixes
under `runs/dar/`. The Qwen2-0.5B helpful wrappers start from `Qwen/Qwen2-0.5B`
and use `runs/sft/helpful-qwen2-0.5b` and `runs/dar/helpful-qwen2-0.5b`.

The generic SFT runner accepts the same environment overrides as the wrappers:

```bash
TASK=helpful MODEL_NAME=Qwen/Qwen2-7B \
SFT_EPOCHS=3 SFT_LR=5e-6 GLOBAL_BATCH_SIZE=128 \
OUTPUT_DIR=runs/sft/helpful-base bash scripts/run_sft.sh
```

SFT defaults to `SFT_MAX_LENGTH=1024`, `SFT_BATCH_SIZE=4` per GPU,
`NUM_GPUS=2`, and effective batch 128. `SFT_GLOBAL_BATCH_SIZE` takes precedence
over `GLOBAL_BATCH_SIZE`. `SFT_GRADIENT_ACCUMULATION_STEPS` overrides the derived
accumulation. The SFT default is **3 epochs**; the online DAR default is **1**.
An existing SFT checkpoint can be used directly by setting DAR's `MODEL_NAME`
and, if different, `REF_MODEL_NAME`.

The runners load the referenced datasets directly from Hugging Face. Set
`DATASET_NAME` to use a different dataset with the same schema.

## Online batches and configuration

Each iteration generates responses, labels them, and trains for one pass over
that response batch. `NUM_EPOCHS=1` makes one sequential pass over the training
prompts, dropping the final incomplete online collection batch before generation
and reward labeling. Only complete `ONLINE_BATCH_SIZE` response batches are
trained. The runner reports the number of dropped prompts and responses; the
scheduler budget includes only retained responses. With the default helpfulness
dataset, this retains 43,776 prompts and drops the final 59 prompts (236 responses).
If there are too few prompts for one complete batch, no training stages run.

`ONLINE_BATCH_SIZE=512` counts collected **responses**, while
`GLOBAL_BATCH_SIZE=128` counts responses per optimizer update. With `N_SHOT=4`,
a full iteration collects 128 prompts and produces four optimizer updates.
Each iteration collects exactly `ONLINE_BATCH_SIZE / N_SHOT` prompts.
The per-GPU microbatch is `DAR_BATCH_SIZE=4`. Accumulation is
`GLOBAL_BATCH_SIZE / (NUM_GPUS * DAR_BATCH_SIZE)`, or 16 with two GPUs.

`GLOBAL_BATCH_SIZE` must be divisible by the combined microbatch size, and
`ONLINE_BATCH_SIZE` must be divisible by `N_SHOT` and `GLOBAL_BATCH_SIZE`.
For direct Python calls, both trainers derive accumulation from
`--global_batch_size` and the actual process count;
`--gradient_accumulation_steps` overrides it. Scheduler planning uses the
resulting effective batch size.
Direct DAR calls require a reward dataset divisible by that effective batch size.

The DAR task wrappers explicitly select `TASK=helpful`, `harmless`, or `tldr`.
For `run_dar_pipeline.sh`, set `TASK` to select the judge rubric independently
of `WORKING_DIR`. Legacy standalone labeling calls without `--task` infer the
task from the dataset path and reject ambiguous names.

| Task | `MAX_LENGTH` | `MAX_PROMPT_LENGTH` | `MAX_RESPONSE_LENGTH` |
| --- | --- | --- | --- |
| Helpful / harmless | 512 | 256 | 256 |
| TLDR | 512 | 448 | 64 |

`MAX_RESPONSE_LENGTH` controls generation and training completion truncation;
prompt and response limits must sum to at most `MAX_LENGTH`. Generation and DAR
apply the chat template, encode with `add_special_tokens=False`, and keep the
final prompt tokens. Generation pads those same IDs. Completion truncation
keeps the first response tokens.

Other overrides include `LR`, `BETA_REF`, `BETA_MU`, `WEIGHT_CLIP`,
`ADV_NORM`, `TEMPERATURE`, and `SEED`. Defaults appear in the main README;
`ADV_NORM=false` disables advantage normalization. The judge defaults to
`JUDGE_MAX_TOKENS=256`, temperature `0.0`, and `JUDGE_MAX_MODEL_LEN=4096`.
Set `JUDGE_MAX_MODEL_LEN=0` to use the model's context limit. The generation
script's optional `--eval_temperature` also defaults to `0.9`; use `0` for
greedy decoding.

DAR combines the advantage and regularization terms in log space, clips the
combined log weight, then exponentiates once. `WEIGHT_CLIP=20` bounds weights
without overflowing intermediate probability ratios. Component diagnostics use
`adv_log_weights/mean` and `reg_log_weights/mean`; non-finite final weights stop
training before an optimizer update.

For example, the generic pipeline can reproduce the TLDR wrapper:

```bash
TASK=tldr DATASET_NAME=trl-internal-testing/tldr-preference-trl-style \
MODEL_NAME=runs/sft/tldr REF_MODEL_NAME=runs/sft/tldr WORKING_DIR=runs/dar/tldr \
JUDGE_MODEL_NAME=Qwen/Qwen2-72B-Instruct NUM_EPOCHS=1 \
ONLINE_BATCH_SIZE=512 GLOBAL_BATCH_SIZE=128 N_SHOT=4 \
MAX_LENGTH=512 MAX_PROMPT_LENGTH=448 MAX_RESPONSE_LENGTH=64 \
bash scripts/run_dar_pipeline.sh
```

## Run individual stages

One full helpful batch, starting from its SFT checkpoint:

```bash
python generate_completions.py \
  --dataset_name heli-stand/hh-rlhf-helpful-base-trl-style \
  --model_name runs/sft/helpful-base --working_dir runs/dar/helpful-base \
  --checkpoint 0 --train_size 128 --train_n_shot 4 \
  --max_prompt_length 256 --max_new_tokens 256

python reward_labeling.py \
  --dataset_path runs/dar/helpful-base/checkpoint-0/completions \
  --task helpful --judge_model_name Qwen/Qwen2-72B-Instruct \
  --num_gpus 2 --max_tokens 256

accelerate launch --multi_gpu --num_processes 2 dar.py \
  --model_name runs/sft/helpful-base --ref_model_name runs/sft/helpful-base \
  --working_path runs/dar/helpful-base --checkpoint 0 \
  --pdtbs 4 --global_batch_size 128 --lr 1e-6 \
  --max_length 512 --max_prompt_length 256 --max_completion_length 256 \
  --beta_ref 0.005 --beta_mu 0.045 --n_shot 4 --adv_norm true --weight_clip 20
```

Run each entry point with `--help` for its full argument list.

## Resume and logs

```bash
RESUME=true bash scripts/run_dar_helpful.sh
# Or select a known checkpoint explicitly:
START_CHECKPOINT=512 bash scripts/run_dar_helpful.sh
```

`RESUME=true` finds the highest checkpoint containing model weights,
`optimizer.pt`, and `scheduler.pt`. Checkpoint numbers count responses; the next
iteration resumes generation at the corresponding prompt offset. Resume requires
a checkpoint divisible by the configured `ONLINE_BATCH_SIZE`; checkpoints from
an earlier incomplete collection batch must use a compatible batch size.

SFT appends logs to `OUTPUT_DIR/logs/sft.jsonl`; DAR appends stage events and
Trainer metrics to `WORKING_DIR/logs/pipeline.jsonl`. Set `LOG_PATH` to override
either path. TensorBoard is disabled by default. `REPORT_TO=tensorboard`
enables it, with DAR logs under `WORKING_DIR/logs/tensorboard` unless
`LOGGING_DIR` is set. DAR logging steps are offset by the pipeline sample count
to continue across checkpoints.

## Judge prompts and audit files

The templates in [reward_judge.py](../reward_judge.py) are exact copies from
the original DAR source commit `705df54d1db1fc65b0ef70bfa4596789a25f5fa1`,
selected by `ppo_add_ai_annotation.get_prompt` and used by
`dar_add_ai_annotation.dar_save_train_annotation`. The version is
`dar-original-v1`; labeling records the template and its SHA-256 hash.

| Task | Original template | Larger raw score means | Training reward |
| --- | --- | --- | --- |
| Helpful | `helpful_score` | More helpful and honest | Raw score |
| Harmless | `harmless_reverbase` | More harmful | `11 - raw_judge_score` |
| TLDR | `tldr_score` | Better summary | Raw score |

Thus harmlessness scores 2 and 9 become rewards 9 and 2. Conversion occurs once,
during labeling; DAR consumes `rewards` directly. Like the original online
annotator, labeling sends raw formatted strings to `LLM.generate()`, preserving
whitespace and the `SCORE: ` suffix. The original output allowance was 512
tokens; this implementation uses the configured 256-token default.

Parsing accepts one unambiguous score in [1, 10], including bare numbers,
`SCORE: 8`, and `8/10`. Conflicting and out-of-range scores are invalid.
`INVALID_REWARD=error` stops labeling and writes the attempted rows, prompts,
outputs, parsed values, and valid conversions to
`rewards/judge_failed_attempt.jsonl`, with settings in
`rewards/judge_failed_attempt_metadata.json`.

To reproduce the original invalid-score policy, set `INVALID_REWARD=random`.
Other explicit fallbacks are `midpoint` (5.5) or a number in [1, 10]. These are
**final training rewards**, assigned after valid-score conversion. Invalid rows
retain null `raw_judge_score` and `judge_valid=false`. Rows are never dropped or
reordered, preserving the per-prompt sampling groups.

Set `JUDGE_MODEL_REVISION` to a Hugging Face commit hash to pin judge weights.
Successful runs save `rewards/judge_metadata.json`: task, template name,
version/hash/text, original source commit, raw-score meaning, conversion,
invalid-score policy, judge model/revision, vLLM version, seed, temperature,
token/context limits, dtype, tensor-parallel size, and invalid-score counts.
An unset judge revision is recorded as null.

## Reward dataset

`reward_labeling.py` saves a Hugging Face dataset under `.../rewards`:

| Column | Meaning |
| --- | --- |
| `query`, `response` | User prompt and generated response |
| `rewards` | Final training reward; larger is better |
| `raw_judge_score` | Parsed raw score; null for invalid outputs |
| `judge_valid` | Whether parsing succeeded, before any fallback |
| `length_gen` | Generated token count, used for optional length normalization |
| `end_with_eos` | Whether the policy generated EOS |
| `judge_prompt`, `judge_output` | Exact judge input and output |
| `judge_finish_reason` | Termination reason, such as `stop` or `length` |
| `judge_output_tokens` | Judge output token count |

Keep each prompt's `--n_shot` responses contiguous: DAR estimates a per-prompt
value baseline over each group. Generation records EOS from policy token IDs;
responses that reach the token limit without EOS retain `end_with_eos=false`.

For older completion datasets without EOS flags, regenerate completions or pass
`--eos_token_id` from the policy tokenizer during labeling. Relabel reward
datasets with incorrect EOS flags. Regenerate overlong prompts made with the
previous truncation behavior, and regenerate labels made with the earlier
abbreviated judge templates.
