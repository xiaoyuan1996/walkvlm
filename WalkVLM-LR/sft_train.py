#!/usr/bin/env python3
"""SFT Qwen2-VL-2B-Instruct on WAD navigation reminders (prompt -> alter)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "WalkVLM-LR/vlm_grpo_template/src"))
from open_r1.train_navigation import PROMPT  # noqa: E402


class NavigationSFTDataset(Dataset):
    def __init__(self, dataset_path, image_root, frame_index=8):
        self.items = []
        with Path(dataset_path).open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                reference = row.get("alter")
                if not isinstance(reference, str) or not reference.strip():
                    continue
                folder = Path(row["frame_path"])
                image = next((p for s in ("jpg", "jpeg", "png")
                              if (p := Path(image_root) / folder / f"{frame_index}.{s}").is_file()), None)
                if image is None:
                    continue
                self.items.append((str(image), reference.strip()))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def make_collate(processor):
    user_msg = {"role": "user", "content": [
        {"type": "image", "text": None}, {"type": "text", "text": PROMPT},
    ]}
    prompt_text = processor.apply_chat_template([user_msg], tokenize=False, add_generation_prompt=True)

    def collate(features):
        assert len(features) == 1, "SFT uses per_device_train_batch_size=1"
        image_path, completion = features[0]
        image = Image.open(image_path).convert("RGB")
        assistant_msg = {"role": "assistant", "content": [{"type": "text", "text": completion}]}
        full_text = processor.apply_chat_template(
            [user_msg, assistant_msg], tokenize=False, add_generation_prompt=False
        )
        base = dict(return_tensors="pt", padding=True, truncation=False, add_special_tokens=False)
        prompt_inputs = processor(text=[prompt_text], images=[image], **base)
        full_inputs = processor(text=[full_text], images=[image], **base)
        prompt_len = prompt_inputs["input_ids"].shape[1]
        input_ids = full_inputs["input_ids"]
        if input_ids.shape[1] <= prompt_len:
            raise ValueError("SFT completion produced no tokens")
        labels = input_ids.clone()
        labels[:, :prompt_len] = -100
        labels[labels == processor.tokenizer.pad_token_id] = -100
        batch = {
            "input_ids": input_ids,
            "attention_mask": full_inputs["attention_mask"],
            "labels": labels,
            "pixel_values": full_inputs["pixel_values"],
            "image_grid_thw": full_inputs["image_grid_thw"],
        }
        if "mm_token_type_ids" in full_inputs:
            batch["mm_token_type_ids"] = full_inputs["mm_token_type_ids"]
        return batch

    return collate


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name_or_path", default=ROOT / "WalkVLM-LR/checkpoint/qwen2vl")
    p.add_argument("--dataset_path", default=ROOT / "wad_dataset/train_withkey.json")
    p.add_argument("--image_root", default=ROOT / "wad_dataset/src_data")
    p.add_argument("--output_dir", default=ROOT / "outputs/walkvlm-lr-sft")
    p.add_argument("--learning_rate", type=float, default=1e-5)
    p.add_argument("--num_train_epochs", type=float, default=1.0)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=4)
    p.add_argument("--warmup_steps", type=int, default=8)
    p.add_argument("--min_pixels", type=int, default=3136)
    p.add_argument("--max_pixels", type=int, default=262144)
    p.add_argument("--save_steps", type=int, default=100)
    p.add_argument("--logging_steps", type=int, default=10)
    args = p.parse_args()

    set_seed(42)
    processor = AutoProcessor.from_pretrained(args.model_name_or_path)
    image_processor = processor.image_processor
    image_processor.max_pixels = args.max_pixels
    image_processor.size["longest_edge"] = args.max_pixels
    image_processor.min_pixels = args.min_pixels
    image_processor.size["shortest_edge"] = args.min_pixels
    processor.tokenizer.padding_side = "left"
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    model = AutoModelForImageTextToText.from_pretrained(
        args.model_name_or_path, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    dataset = NavigationSFTDataset(args.dataset_path, args.image_root)
    print(json.dumps({"sft_samples": len(dataset)}), flush=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=2,
        ddp_find_unused_parameters=False,
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=make_collate(processor),
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
