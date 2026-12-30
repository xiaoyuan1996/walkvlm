#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

print_help() {
    cat <<'EOF'
Usage: bash run_grpo_query_gene.sh [GRPO training arguments]

Paths are relative to WalkStream/src/reminder_generation, not the calling shell.
The default data path is the repository's WAD directory (not WalkStream's WRD).
With the keywords reward, the default --keyword_source annotated requires
explicit keywords. For public WAD without these labels, opt in to a text-derived
proxy; it is not the original keyword supervision:

  bash run_grpo_query_gene.sh --dataset_path ../../../wad_dataset \
    --keyword_source annotated_or_text --num_train_epochs 2 \
    --output_dir ../checkpoint/grpo_model

For WRD training, use the full V4 keyword annotations included in this repository:
  bash run_grpo_query_gene.sh --dataset_name WRD \
    --dataset_path ../wrd_dataset/annotations/train_v4_with_keywords.json \
    --image_root /path/to/frames --keyword_source annotated

Environment overrides (training flags passed on the CLI take precedence):
  MODEL_NAME_OR_PATH   default: Qwen/Qwen2-VL-2B-Instruct
  OUTPUT_DIR           default: ../checkpoint/grpo_model
  DATASET_PATH         default: ../../../wad_dataset
  RUN_NAME             default: walkstream-grpo-query-gene
  NUM_TRAIN_EPOCHS     default: 2
  ACCELERATE_CONFIG    default: configs/zero2.yaml (8 processes, bf16)
  CUDA_VISIBLE_DEVICES default: 0,1,2,3,4,5,6,7
  MAIN_PROCESS_PORT    default: 8080
  DEBUG_MODE           default: true
  LOG_PATH             default: ./debug_log_2b_0307_think.txt

This help does not load Python or test training. For the parser's full help in
an installed training environment, run from the reminder_generation directory:
  python -m src.open_r1.grpo_query_gene --help
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    print_help
    exit 0
fi

if ! command -v accelerate >/dev/null 2>&1; then
    echo "未找到 accelerate，请先在训练环境中安装 WalkStream 的依赖。" >&2
    exit 1
fi

if ! python -c "import deepspeed" >/dev/null 2>&1; then
    echo "未检测到 deepspeed。完整训练前请先安装 DeepSpeed，并优先在 Linux + CUDA 环境下运行。" >&2
    exit 1
fi

export DEBUG_MODE="${DEBUG_MODE:-true}"
export LOG_PATH="${LOG_PATH:-./debug_log_2b_0307_think.txt}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"

MODEL_NAME_OR_PATH="${MODEL_NAME_OR_PATH:-Qwen/Qwen2-VL-2B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-../checkpoint/grpo_model}"
DATASET_PATH="${DATASET_PATH:-../../../wad_dataset}"
RUN_NAME="${RUN_NAME:-walkstream-grpo-query-gene}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-2}"
ACCELERATE_CONFIG="${ACCELERATE_CONFIG:-configs/zero2.yaml}"

exec accelerate launch --config_file "${ACCELERATE_CONFIG}" \
    --main_process_port "${MAIN_PROCESS_PORT:-8080}" --module src.open_r1.grpo_query_gene \
    --output_dir "${OUTPUT_DIR}" \
    --model_name_or_path "${MODEL_NAME_OR_PATH}" \
    --dataset_name WAD \
    --dataset_path "${DATASET_PATH}" \
    --max_prompt_length 1024 \
    --max_completion_length 700 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --logging_steps 1 \
    --bf16 \
    --gradient_checkpointing true \
    --attn_implementation flash_attention_2 \
    --max_pixels 401408 \
    --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
    --run_name "${RUN_NAME}" \
    --save_steps 100 \
    --save_only_model true \
    --eval_strategy no \
    --report_to none \
    "$@"
