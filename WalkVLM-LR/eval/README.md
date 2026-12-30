# WalkVLM-LR evaluation

Scripts to run inference on the WAD test split and compute ROUGE and CLIP-based Keyword Density.

## Files

| File | Purpose |
|---|---|
| `run_inference.py` | Greedy inference on `wad_dataset/test_alter.json` (or `test_QA.json`) with a trained checkpoint |
| `merge_preds.py` | Merge sharded prediction files into one sorted JSONL |
| `run_eval_pipeline.sh` | Run 8-shard inference, merge, ROUGE, and Keyword Density in one command |
| `metrics/rouge.py` | Mean ROUGE-1 / ROUGE-2 / ROUGE-L F1 (Porter stemming, `rouge-score`) |
| `metrics/keyword_density.py` | Mean CLIP text-similarity keyword density (threshold `0.9`) |
| `metrics/test_alter_withkey.json` | Keyword annotations for the 1,007 `test_alter` reminders, joined by `frame_path` |

## Setup

```bash
pip install 'rouge-score' 'transformers' 'torch' 'pillow'
```

Inference needs the WAD test frames under the frame root (for example `wad_dataset/src_data/<frame_path>/8.jpg`). The keyword metric needs CLIP weights at `WalkVLM-LR/checkpoint/clip` (see `WalkVLM-LR/checkpoint/download_checkpoint.sh`) or `--clip_model PATH`.

## End-to-end pipeline

From the repository root:

```bash
bash WalkVLM-LR/eval/run_eval_pipeline.sh \
  outputs/walkvlm-lr-sft-grpo \
  eval/test_outputs
```

Arguments are `<model_dir> <output_dir> [python]`. The pipeline writes sharded predictions, `test_alter_preds.jsonl`, `rouge.json`, and `keyword_density.json` into the output directory.

To run on a single GPU or fewer shards, invoke `run_inference.py` directly and merge afterwards:

```bash
python3 WalkVLM-LR/eval/run_inference.py \
  --split test_alter --shard 0 --num_shards 1 \
  --model outputs/walkvlm-lr-sft-grpo --out_dir eval/test_outputs
python3 WalkVLM-LR/eval/merge_preds.py eval/test_outputs test_alter
```

`run_inference.py` uses the same prompt, frame index (`8.jpg`), and resize limits (`--min_pixels 3136 --max_pixels 262144`) as training, with greedy decoding and `--max_new_tokens 64`. Each output record stores `index`, `frame_path`, `reference`, `prediction`, and the WAD metadata fields.

## Metrics

```bash
# ROUGE-1/2/L F1 (fields: reference / prediction)
python3 WalkVLM-LR/eval/metrics/rouge.py eval/test_outputs/test_alter_preds.jsonl \
  --out eval/test_outputs/rouge.json

# CLIP keyword density using the bundled test keywords
python3 WalkVLM-LR/eval/metrics/keyword_density.py eval/test_outputs/test_alter_preds.jsonl \
  --keywords_file WalkVLM-LR/eval/metrics/test_alter_withkey.json \
  --clip_model WalkVLM-LR/checkpoint/clip \
  --out eval/test_outputs/keyword_density.json
```

Example outputs:

```json
{"rouge1": 0.44739, "rouge2": 0.30226, "rougeL": 0.40628, "scored": 1007, "skipped": {"missing_prediction": 0, "missing_reference": 0}}
{"keyword_density": 0.60364, "threshold": 0.9, "scored": 1007, "skipped": {"missing_keywords": 0, "missing_prediction": 0}}
```

Both scripts accept JSON Lines or JSON arrays and skip records missing predictions/references/keywords instead of scoring them as zero.
