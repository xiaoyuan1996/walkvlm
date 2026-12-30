#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
SFT_SCRIPT="$SCRIPT_DIR/../sft_train.py"

if [[ -n "${ACCELERATE_CONFIG:-}" ]]; then
    exec "${PYTHON:-python3}" -m accelerate.commands.launch \
        --config_file "$ACCELERATE_CONFIG" "$SFT_SCRIPT" "$@"
fi
exec "${PYTHON:-python3}" "$SFT_SCRIPT" "$@"
