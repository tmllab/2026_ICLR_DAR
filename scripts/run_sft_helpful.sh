#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TASK="${TASK:-helpful}"
exec bash "$SCRIPT_DIR/run_sft.sh"
