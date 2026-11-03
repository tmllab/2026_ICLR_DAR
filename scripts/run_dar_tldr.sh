#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TASK="${TASK:-tldr}"
export MODEL_NAME="${MODEL_NAME:-runs/sft/tldr}"
export REF_MODEL_NAME="${REF_MODEL_NAME:-$MODEL_NAME}"
export DATASET_NAME="${DATASET_NAME:-trl-internal-testing/tldr-preference-trl-style}"
export WORKING_DIR="${WORKING_DIR:-runs/dar/tldr}"
export MAX_LENGTH="${MAX_LENGTH:-512}"
export MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-448}"
export MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-64}"

exec bash "$SCRIPT_DIR/run_dar_pipeline.sh"
