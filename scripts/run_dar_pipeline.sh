#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1

# Minimal single-node DAR loop. Override values with environment variables:
#   DATASET_NAME=... MODEL_NAME=... JUDGE_MODEL_NAME=... NUM_EPOCHS=1 bash scripts/run_dar_pipeline.sh

DATASET_NAME="${DATASET_NAME:-heli-stand/hh-rlhf-helpful-base-trl-style}"
TASK="${TASK:-helpful}"
MODEL_NAME="${MODEL_NAME:-runs/sft/helpful-base}"
REF_MODEL_NAME="${REF_MODEL_NAME:-$MODEL_NAME}"
JUDGE_MODEL_NAME="${JUDGE_MODEL_NAME:-Qwen/Qwen2-72B-Instruct}"
JUDGE_MAX_MODEL_LEN="${JUDGE_MAX_MODEL_LEN:-4096}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-256}"
JUDGE_MODEL_REVISION="${JUDGE_MODEL_REVISION:-}"
INVALID_REWARD="${INVALID_REWARD:-error}"
WORKING_DIR="${WORKING_DIR:-runs/dar/helpful-base}"
LOG_PATH="${LOG_PATH:-$WORKING_DIR/logs/pipeline.jsonl}"
REPORT_TO="${REPORT_TO:-none}"
LOGGING_DIR="${LOGGING_DIR:-$WORKING_DIR/logs/tensorboard}"
PYTHON="${PYTHON:-python}"
ACCELERATE="${ACCELERATE:-accelerate}"
RESUME="${RESUME:-false}"
START_CHECKPOINT="${START_CHECKPOINT:-0}"

NUM_GPUS="${NUM_GPUS:-2}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-128}"
ONLINE_BATCH_SIZE="${ONLINE_BATCH_SIZE:-512}"
DAR_BATCH_SIZE="${DAR_BATCH_SIZE:-4}"
N_SHOT="${N_SHOT:-4}"

LR="${LR:-1e-6}"
BETA_REF="${BETA_REF:-0.005}"
BETA_MU="${BETA_MU:-0.045}"
WEIGHT_CLIP="${WEIGHT_CLIP:-20}"
ADV_NORM="${ADV_NORM:-true}"
MAX_LENGTH="${MAX_LENGTH:-512}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-256}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-${MAX_NEW_TOKENS:-256}}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-$MAX_RESPONSE_LENGTH}"
SEED="${SEED:-42}"
TEMPERATURE="${TEMPERATURE:-0.9}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"

if ((NUM_GPUS <= 0)); then
  echo "NUM_GPUS=$NUM_GPUS must be positive." >&2
  exit 1
fi
case "$TASK" in
  helpful | harmless | tldr) ;;
  *) echo "TASK must be one of: helpful, harmless, tldr." >&2; exit 2 ;;
esac
if ((ONLINE_BATCH_SIZE <= 0)); then
  echo "ONLINE_BATCH_SIZE=$ONLINE_BATCH_SIZE must be positive." >&2
  exit 1
fi
if ((GLOBAL_BATCH_SIZE <= 0)); then
  echo "GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE must be positive." >&2
  exit 1
fi
if ((DAR_BATCH_SIZE <= 0)); then
  echo "DAR_BATCH_SIZE=$DAR_BATCH_SIZE must be positive." >&2
  exit 1
fi
if ((N_SHOT <= 0)); then
  echo "N_SHOT=$N_SHOT must be positive." >&2
  exit 1
fi
if ((ONLINE_BATCH_SIZE % N_SHOT != 0)); then
  echo "ONLINE_BATCH_SIZE=$ONLINE_BATCH_SIZE must be divisible by N_SHOT=$N_SHOT." >&2
  exit 1
fi
dar_micro_batch=$((NUM_GPUS * DAR_BATCH_SIZE))
if ((GLOBAL_BATCH_SIZE % dar_micro_batch != 0)); then
  echo "GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS * DAR_BATCH_SIZE = $dar_micro_batch." >&2
  exit 1
fi
if ((ONLINE_BATCH_SIZE % GLOBAL_BATCH_SIZE != 0)); then
  echo "ONLINE_BATCH_SIZE=$ONLINE_BATCH_SIZE must be divisible by GLOBAL_BATCH_SIZE=$GLOBAL_BATCH_SIZE." >&2
  exit 1
fi
PROMPTS_PER_STEP=$((ONLINE_BATCH_SIZE / N_SHOT))
if ((NUM_EPOCHS <= 0)); then
  echo "NUM_EPOCHS=$NUM_EPOCHS must be positive." >&2
  exit 1
fi
if ((MAX_LENGTH <= 0)); then
  echo "MAX_LENGTH=$MAX_LENGTH must be positive." >&2
  exit 1
fi
if ((MAX_PROMPT_LENGTH <= 0)); then
  echo "MAX_PROMPT_LENGTH=$MAX_PROMPT_LENGTH must be positive." >&2
  exit 1
fi
if ((MAX_RESPONSE_LENGTH <= 0)); then
  echo "MAX_RESPONSE_LENGTH=$MAX_RESPONSE_LENGTH must be positive." >&2
  exit 1
fi
if ((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH > MAX_LENGTH)); then
  echo "MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH must be <= MAX_LENGTH." >&2
  exit 1
fi

TRAIN_DATASET_SIZE="$(
  DATASET_NAME="$DATASET_NAME" "$PYTHON" -c 'import os; from datasets import load_dataset; print(len(load_dataset(os.environ["DATASET_NAME"])["train"]))'
)"
if ((TRAIN_DATASET_SIZE <= 0)); then
  echo "Train split is empty for DATASET_NAME=$DATASET_NAME." >&2
  exit 1
fi
REQUESTED_PROMPTS=$((TRAIN_DATASET_SIZE * NUM_EPOCHS))
TOTAL_PROMPTS=$((REQUESTED_PROMPTS / PROMPTS_PER_STEP * PROMPTS_PER_STEP))
DROPPED_PROMPTS=$((REQUESTED_PROMPTS - TOTAL_PROMPTS))
TOTAL_ONLINE_STEPS=$((TOTAL_PROMPTS * N_SHOT))
if ((DROPPED_PROMPTS > 0)); then
  echo "Dropping the final $DROPPED_PROMPTS prompts ($((DROPPED_PROMPTS * N_SHOT)) responses): fewer than ONLINE_BATCH_SIZE=$ONLINE_BATCH_SIZE."
fi
if ((TOTAL_PROMPTS == 0)); then
  echo "No complete online batch available; no training stages will run."
  exit 0
fi

is_true() {
  case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
    1 | true | yes | y) return 0 ;;
    0 | false | no | n) return 1 ;;
    *) echo "Expected a boolean value, got '$1'" >&2; exit 2 ;;
  esac
}

has_model_weights() {
  local checkpoint_dir="$1"
  [[ -f "$checkpoint_dir/config.json" ]] || return 1
  compgen -G "$checkpoint_dir/model*.safetensors" > /dev/null && return 0
  compgen -G "$checkpoint_dir/pytorch_model*.bin" > /dev/null && return 0
  return 1
}

is_resumable_checkpoint() {
  local checkpoint_dir="$1"
  has_model_weights "$checkpoint_dir" || return 1
  [[ -f "$checkpoint_dir/optimizer.pt" ]] || return 1
  [[ -f "$checkpoint_dir/scheduler.pt" ]] || return 1
}

last_resumable_checkpoint() {
  local last_checkpoint=0
  local checkpoint_dir
  shopt -s nullglob
  for checkpoint_dir in "$WORKING_DIR"/checkpoint-*; do
    [[ -d "$checkpoint_dir" ]] || continue
    local checkpoint_name="${checkpoint_dir##*/}"
    local checkpoint_step="${checkpoint_name#checkpoint-}"
    [[ "$checkpoint_step" =~ ^[0-9]+$ ]] || continue
    ((checkpoint_step > 0)) || continue
    if is_resumable_checkpoint "$checkpoint_dir" && ((checkpoint_step > last_checkpoint)); then
      last_checkpoint="$checkpoint_step"
    fi
  done
  shopt -u nullglob
  echo "$last_checkpoint"
}

if is_true "$RESUME"; then
  START_CHECKPOINT="$(last_resumable_checkpoint)"
  if ((START_CHECKPOINT > 0)); then
    echo "Resuming from checkpoint-$START_CHECKPOINT"
  else
    echo "No resumable checkpoint found; starting from checkpoint-0"
  fi
elif ((START_CHECKPOINT > 0)); then
  if ! is_resumable_checkpoint "$WORKING_DIR/checkpoint-$START_CHECKPOINT"; then
    echo "checkpoint-$START_CHECKPOINT is missing model, optimizer, or scheduler state." >&2
    exit 1
  fi
fi

if ((START_CHECKPOINT % N_SHOT != 0)); then
  echo "checkpoint-$START_CHECKPOINT is not divisible by N_SHOT=$N_SHOT; cannot infer the prompt offset." >&2
  exit 1
fi
if ((START_CHECKPOINT % ONLINE_BATCH_SIZE != 0)); then
  echo "checkpoint-$START_CHECKPOINT is not divisible by ONLINE_BATCH_SIZE=$ONLINE_BATCH_SIZE; resume requires a complete online batch boundary." >&2
  exit 1
fi

START_PROMPT_OFFSET=$((START_CHECKPOINT / N_SHOT))
if ((START_PROMPT_OFFSET >= TOTAL_PROMPTS)); then
  echo "checkpoint-$START_CHECKPOINT already reaches all complete online batches for NUM_EPOCHS=$NUM_EPOCHS over $TRAIN_DATASET_SIZE train prompts."
  exit 0
fi

echo "Training for NUM_EPOCHS=$NUM_EPOCHS over $TRAIN_DATASET_SIZE train prompts."
echo "Using $TOTAL_PROMPTS prompts ($TOTAL_ONLINE_STEPS responses) in complete online batches."
echo "Starting from checkpoint-$START_CHECKPOINT."
echo "Collecting $ONLINE_BATCH_SIZE responses per online batch; effective batch size $GLOBAL_BATCH_SIZE ($((ONLINE_BATCH_SIZE / GLOBAL_BATCH_SIZE)) optimizer updates per full online batch)."

launch_args=(launch --num_processes "$NUM_GPUS" --num_machines 1 --mixed_precision no --dynamo_backend no)
if ((NUM_GPUS > 1)); then
  launch_args+=(--multi_gpu)
fi
judge_args=(--task "$TASK" --invalid_reward "$INVALID_REWARD")
if [[ -n "$JUDGE_MODEL_REVISION" ]]; then
  judge_args+=(--judge_model_revision "$JUDGE_MODEL_REVISION")
fi

for ((prompt_offset = START_PROMPT_OFFSET; prompt_offset < TOTAL_PROMPTS; prompt_offset += PROMPTS_PER_STEP)); do
  checkpoint=$((prompt_offset * N_SHOT))
  train_size="$PROMPTS_PER_STEP"

  "$PYTHON" generate_completions.py \
    --dataset_name "$DATASET_NAME" \
    --model_name "$MODEL_NAME" \
    --working_dir "$WORKING_DIR" \
    --checkpoint "$checkpoint" \
    --prompt_offset "$prompt_offset" \
    --log_path "$LOG_PATH" \
    --train_size "$train_size" \
    --train_n_shot "$N_SHOT" \
    --max_prompt_length "$MAX_PROMPT_LENGTH" \
    --max_new_tokens "$MAX_RESPONSE_LENGTH" \
    --temperature "$TEMPERATURE" \
    --attn_implementation "$ATTN_IMPLEMENTATION" \
    --seed "$SEED"

  "$PYTHON" reward_labeling.py \
    --dataset_path "$WORKING_DIR/checkpoint-$checkpoint/completions" \
    --log_path "$LOG_PATH" \
    --judge_model_name "$JUDGE_MODEL_NAME" \
    --num_gpus "$NUM_GPUS" \
    --max_model_len "$JUDGE_MAX_MODEL_LEN" \
    --max_tokens "$JUDGE_MAX_TOKENS" \
    "${judge_args[@]}" \
    --seed "$SEED"

  "$ACCELERATE" "${launch_args[@]}" dar.py \
    --model_name "$MODEL_NAME" \
    --ref_model_name "$REF_MODEL_NAME" \
    --working_path "$WORKING_DIR" \
    --checkpoint "$checkpoint" \
    --pdtbs "$DAR_BATCH_SIZE" \
    --global_batch_size "$GLOBAL_BATCH_SIZE" \
    --gradient_accumulation_steps "$((GLOBAL_BATCH_SIZE / dar_micro_batch))" \
    --lr "$LR" \
    --max_length "$MAX_LENGTH" \
    --max_prompt_length "$MAX_PROMPT_LENGTH" \
    --max_completion_length "$MAX_RESPONSE_LENGTH" \
    --attn_implementation "$ATTN_IMPLEMENTATION" \
    --log_path "$LOG_PATH" \
    --report_to "$REPORT_TO" \
    --logging_dir "$LOGGING_DIR" \
    --total_online_steps "$TOTAL_ONLINE_STEPS" \
    --beta_ref "$BETA_REF" \
    --beta_mu "$BETA_MU" \
    --n_shot "$N_SHOT" \
    --adv_norm "$ADV_NORM" \
    --weight_clip "$WEIGHT_CLIP"
done
