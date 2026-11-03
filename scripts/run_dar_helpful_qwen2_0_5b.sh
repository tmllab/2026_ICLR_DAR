#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TASK="${TASK:-helpful}"
export MODEL_NAME="${MODEL_NAME:-runs/sft/helpful-qwen2-0.5b}"
export REF_MODEL_NAME="${REF_MODEL_NAME:-$MODEL_NAME}"
export DATASET_NAME="${DATASET_NAME:-trl-internal-testing/hh-rlhf-helpful-base-trl-style}"
export WORKING_DIR="${WORKING_DIR:-runs/dar/helpful-qwen2-0.5b}"
export MAX_LENGTH="${MAX_LENGTH:-512}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-256}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-256}"

exec bash "$SCRIPT_DIR/run_dar_pipeline.sh"
