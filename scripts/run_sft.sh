#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1

# Task-selectable SFT stage used to initialize online DAR.
#   TASK=helpful bash scripts/run_sft.sh

TASK="${TASK:-helpful}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2-7B}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/sft}"
ACCELERATE="${ACCELERATE:-accelerate}"
NUM_GPUS="${NUM_GPUS:-2}"
MASTER_PORT="${MASTER_PORT:-$(( RANDOM % (50000 - 30000 + 1 ) + 30000 ))}"

SFT_EPOCHS="${SFT_EPOCHS:-3}"
SFT_BATCH_SIZE="${SFT_BATCH_SIZE:-4}"
SFT_GLOBAL_BATCH_SIZE="${SFT_GLOBAL_BATCH_SIZE:-${GLOBAL_BATCH_SIZE:-128}}"
SFT_LR="${SFT_LR:-5e-6}"
SFT_MAX_LENGTH="${SFT_MAX_LENGTH:-1024}"
SFT_MAX_PROMPT_LENGTH="${SFT_MAX_PROMPT_LENGTH:-}"
SFT_MAX_COMPLETION_LENGTH="${SFT_MAX_COMPLETION_LENGTH:-0}"
SFT_WEIGHT_DECAY="${SFT_WEIGHT_DECAY:-0.01}"
SFT_WARMUP_RATIO="${SFT_WARMUP_RATIO:-0.1}"
SFT_MAX_GRAD_NORM="${SFT_MAX_GRAD_NORM:-1.0}"
SFT_OPTIM="${SFT_OPTIM:-adafactor}"
SFT_SAVE_STRATEGY="${SFT_SAVE_STRATEGY:-epoch}"
SFT_LOGGING_STEPS="${SFT_LOGGING_STEPS:-10}"
SFT_EVAL_STEPS="${SFT_EVAL_STEPS:-100}"
SFT_DATASET_NUM_PROC="${SFT_DATASET_NUM_PROC:-1}"
PADDING_SIDE="${PADDING_SIDE:-right}"
SEED="${SEED:-42}"

REPORT_TO="${REPORT_TO:-none}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_2}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
OVERWRITE_OUTPUT_DIR="${OVERWRITE_OUTPUT_DIR:-false}"

if ((NUM_GPUS <= 0)); then
  echo "NUM_GPUS=$NUM_GPUS must be positive." >&2
  exit 1
fi
if ((SFT_BATCH_SIZE <= 0)); then
  echo "SFT_BATCH_SIZE=$SFT_BATCH_SIZE must be positive." >&2
  exit 1
fi
if ((SFT_GLOBAL_BATCH_SIZE <= 0)); then
  echo "SFT_GLOBAL_BATCH_SIZE=$SFT_GLOBAL_BATCH_SIZE must be positive." >&2
  exit 1
fi

if [[ -z "${SFT_GRADIENT_ACCUMULATION_STEPS:-}" ]]; then
  sft_micro_batch=$((NUM_GPUS * SFT_BATCH_SIZE))
  if ((SFT_GLOBAL_BATCH_SIZE % sft_micro_batch != 0)); then
    echo "SFT_GLOBAL_BATCH_SIZE=$SFT_GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS * SFT_BATCH_SIZE = $sft_micro_batch." >&2
    exit 1
  fi
  SFT_GRADIENT_ACCUMULATION_STEPS="$((SFT_GLOBAL_BATCH_SIZE / sft_micro_batch))"
fi
if ((SFT_GRADIENT_ACCUMULATION_STEPS <= 0)); then
  echo "SFT_GRADIENT_ACCUMULATION_STEPS=$SFT_GRADIENT_ACCUMULATION_STEPS must be positive." >&2
  exit 1
fi

case "$(printf '%s' "$TASK" | tr '[:upper:]' '[:lower:]')" in
  helpful)
    DATASET_NAME="${DATASET_NAME:-trl-internal-testing/hh-rlhf-helpful-base-trl-style}"
    DATASET_EVAL_SPLIT="${DATASET_EVAL_SPLIT:-test}"
    OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/helpful-base}"
    SFT_MAX_PROMPT_LENGTH="${SFT_MAX_PROMPT_LENGTH:-0}"
    ;;
  harmless)
    DATASET_NAME="${DATASET_NAME:-heli-stand/hh-rlhf-harmless-base-trl-style}"
    DATASET_EVAL_SPLIT="${DATASET_EVAL_SPLIT:-test}"
    OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/harmless-base}"
    SFT_MAX_PROMPT_LENGTH="${SFT_MAX_PROMPT_LENGTH:-0}"
    ;;
  tldr)
    DATASET_NAME="${DATASET_NAME:-trl-internal-testing/tldr-preference-sft-trl-style}"
    DATASET_EVAL_SPLIT="${DATASET_EVAL_SPLIT:-validation}"
    OUTPUT_DIR="${OUTPUT_DIR:-$OUTPUT_ROOT/tldr}"
    SFT_MAX_PROMPT_LENGTH="${SFT_MAX_PROMPT_LENGTH:-0}"
    ;;
  *)
    echo "TASK must be one of: helpful, harmless, tldr." >&2
    exit 2
    ;;
esac

LOG_PATH="${LOG_PATH:-$OUTPUT_DIR/logs/sft.jsonl}"
LOGGING_DIR="${LOGGING_DIR:-$OUTPUT_DIR/logs/trainer}"
DATASET_TRAIN_SPLIT="${DATASET_TRAIN_SPLIT:-train}"

launch_args=(launch --num_processes "$NUM_GPUS" --num_machines 1 --mixed_precision no --dynamo_backend no --main_process_port "$MASTER_PORT")
if ((NUM_GPUS > 1)); then
  launch_args+=(--multi_gpu)
fi

args=(
  "$ACCELERATE" "${launch_args[@]}" sft.py
  --model_name "$MODEL_NAME"
  --dataset_name "$DATASET_NAME"
  --dataset_train_split "$DATASET_TRAIN_SPLIT"
  --dataset_eval_split "$DATASET_EVAL_SPLIT"
  --output_dir "$OUTPUT_DIR"
  --num_train_epochs "$SFT_EPOCHS"
  --pdtbs "$SFT_BATCH_SIZE"
  --pdebs "$SFT_BATCH_SIZE"
  --global_batch_size "$SFT_GLOBAL_BATCH_SIZE"
  --gradient_accumulation_steps "$SFT_GRADIENT_ACCUMULATION_STEPS"
  --lr "$SFT_LR"
  --max_length "$SFT_MAX_LENGTH"
  --max_prompt_length "$SFT_MAX_PROMPT_LENGTH"
  --max_completion_length "$SFT_MAX_COMPLETION_LENGTH"
  --weight_decay "$SFT_WEIGHT_DECAY"
  --warmup_ratio "$SFT_WARMUP_RATIO"
  --max_grad_norm "$SFT_MAX_GRAD_NORM"
  --optim "$SFT_OPTIM"
  --save_strategy "$SFT_SAVE_STRATEGY"
  --logging_steps "$SFT_LOGGING_STEPS"
  --eval_steps "$SFT_EVAL_STEPS"
  --dataset_num_proc "$SFT_DATASET_NUM_PROC"
  --padding_side "$PADDING_SIDE"
  --seed "$SEED"
  --report_to "$REPORT_TO"
  --logging_dir "$LOGGING_DIR"
  --log_path "$LOG_PATH"
  --overwrite_output_dir "$OVERWRITE_OUTPUT_DIR"
  --attn_implementation "$ATTN_IMPLEMENTATION"
  --torch_dtype "$TORCH_DTYPE"
)

"${args[@]}"
