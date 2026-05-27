#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export TASK="${TASK:-helpful}"
export MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2-0.5B}"
export OUTPUT_DIR="${OUTPUT_DIR:-runs/sft/helpful-qwen2-0.5b}"

exec bash "$SCRIPT_DIR/run_sft.sh"
