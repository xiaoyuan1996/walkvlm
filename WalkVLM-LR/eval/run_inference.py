#!/usr/bin/env python3
"""Greedy inference on WAD test splits with the trained WalkVLM-LR GRPO model."""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, GenerationConfig

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[1]
sys.path.insert(0, str(REPO_ROOT / "WalkVLM-LR/vlm_grpo_template/src"))
from open_r1.train_navigation import PROMPT  # noqa: E402


def find_frame(root, frame_path):
    folder = root / frame_path
    for suffix in ("jpg", "jpeg", "png"):
        candidate = folder / f"8.{suffix}"
        if candidate.is_file():
            return candidate
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("test_alter", "test_QA"), required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--model", default=str(REPO_ROOT / "outputs/walkvlm-lr-grpo"))
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--out_dir", default=str(EVAL_DIR))
    p.add_argument("--min_pixels", type=int, default=3136)
    p.add_argument("--max_pixels", type=int, default=262144)
    p.add_argument("--tag", default="", help="optional filename prefix, e.g. sft_grpo")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.tag}_" if args.tag else ""
    out_path = out_dir / f"{prefix}{args.split}_preds.shard{args.shard}.jsonl"
    rows = [json.loads(line) for line in (REPO_ROOT / "wad_dataset" / f"{args.split}.json").open() if line.strip()]
    indices = [i for i in range(len(rows)) if i % args.num_shards == args.shard]

    processor = AutoProcessor.from_pretrained(args.model)
    image_processor = processor.image_processor
    image_processor.max_pixels = args.max_pixels
    image_processor.size["longest_edge"] = args.max_pixels
    image_processor.min_pixels = args.min_pixels
    image_processor.size["shortest_edge"] = args.min_pixels
    tokenizer = processor.tokenizer
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": 0}
    ).eval()
    config = model.config
    vision_tokens = [
        getattr(config, name, None)
        for name in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id")
    ]
    gc = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id or tokenizer.eos_token_id,
        suppress_tokens=sorted({t for t in vision_tokens if t is not None}) or None,
        use_cache=True,
    )
    messages = [{"role": "user", "content": [
        {"type": "image", "text": None}, {"type": "text", "text": PROMPT},
    ]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    frame_root = REPO_ROOT / "wad_dataset/src_data"

    t0 = time.time()
    with out_path.open("w", encoding="utf-8") as f:
        for n, idx in enumerate(indices, 1):
            row = rows[idx]
            frame = find_frame(frame_root, row["frame_path"])
            rec = {
                "index": idx,
                "split": args.split,
                "frame_path": row["frame_path"],
                "video": row.get("video"),
                "reference": row.get("alter") if args.split == "test_alter" else row.get("QA"),
                "prediction": None,
                "missing_frame": frame is None,
                "danger_level": row.get("danger_level"),
                "area_type": row.get("area_type"),
                "weather_condition": row.get("weather_condition"),
                "traffic_flow_rating": row.get("traffic_flow_rating"),
                "summary": row.get("summary"),
            }
            if frame is not None:
                image = Image.open(frame).convert("RGB")
                inputs = processor(
                    text=[text], images=[image], return_tensors="pt",
                    padding=True, truncation=False, add_special_tokens=False,
                ).to(model.device)
                with torch.no_grad():
                    out = model.generate(**inputs, generation_config=gc)
                generated = out[0, inputs["input_ids"].shape[1]:]
                rec["prediction"] = tokenizer.decode(generated, skip_special_tokens=True).strip()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if n % 20 == 0 or n == len(indices):
                print(f"[{args.split} shard {args.shard}] {n}/{len(indices)} elapsed {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
