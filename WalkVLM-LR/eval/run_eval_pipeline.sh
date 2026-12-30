#!/usr/bin/env bash
set -euo pipefail
MODEL="$1"      # model dir
OUT="$2"        # output dir relative to eval/ or absolute
PYTHON="${3:-../../.venv/bin/python}"
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
mkdir -p "$OUT"
for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i "$PYTHON" run_inference.py --split test_alter --shard $i --num_shards 8 --model "$MODEL" --out_dir "$OUT" > "$OUT/infer_alter_$i.log" 2>&1 &
done
wait
"$PYTHON" merge_preds.py "$OUT" test_alter
"$PYTHON" metrics/rouge.py "$OUT/test_alter_preds.jsonl" --out "$OUT/rouge.json"
"$PYTHON" metrics/keyword_density.py "$OUT/test_alter_preds.jsonl" \
  --keywords_file metrics/test_alter_withkey.json --clip_model ../checkpoint/clip \
  --device cuda:0 --out "$OUT/keyword_density.json"
echo EVAL_PIPELINE_DONE
