#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export PYTHONPATH="$SCRIPT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"

if [[ -n "${ACCELERATE_CONFIG:-}" ]]; then
    for arg in "$@"; do
        case "$arg" in
            -h|--help|--check_data)
                exec "${PYTHON:-python3}" -m open_r1.train_navigation "$@"
                ;;
        esac
    done
    exec "${PYTHON:-python3}" -m accelerate.commands.launch \
        --config_file "$ACCELERATE_CONFIG" --module open_r1.train_navigation "$@"
fi
exec "${PYTHON:-python3}" -m open_r1.train_navigation "$@"
