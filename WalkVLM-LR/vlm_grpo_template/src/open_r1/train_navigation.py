"""Train WalkVLM-LR on keyword-annotated WAD navigation reminders."""

from __future__ import annotations

import argparse
from functools import lru_cache
from importlib import import_module
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING

from .grpo_query_gene import (
    make_accuracy_reward,
    make_accuracy_reward_v2,
    make_fluency_reward,
    make_fluency_reward_v2,
    make_keywords_reward,
    make_keywords_reward_v2,
    make_simplicity_reward,
    make_simplicity_reward_v2,
)

if TYPE_CHECKING:
    from .trainer.grpo_trainer import RewardFunc

REPO_ROOT = Path(__file__).resolve().parents[4]
PROMPT = (
    "Given the image, write a clear, concise navigation reminder for a person who is blind "
    "or has low vision. Identify relevant obstacles, landmarks, pedestrians or vehicles. "
    "Use clear directions, describe important details, and suggest a safe action when needed. "
    "Output only the reminder."
)


def _records(path):
    with path.open(encoding="utf-8") as stream:
        first = next((line for line in stream if line.strip()), "")
        stream.seek(0)
        if first.lstrip().startswith("["):
            yield from enumerate(json.load(stream), 1)
        else:
            for number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        yield number, json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{number}: {exc.msg}") from exc


def load_navigation_rows(path, image_root, *, frame_index=8, limit=None, skip_missing=False):
    """Resolve WAD frames and labels without loading image pixels."""
    if not image_root.is_dir():
        raise ValueError(f"Frame root is not a directory: {image_root}")
    rows, qa, missing = [], 0, 0
    for number, record in _records(path):
        where = f"{path}:{number}"
        if not isinstance(record, dict):
            raise ValueError(f"{where}: expected an object")
        reference = record.get("alter")
        if reference is None or isinstance(reference, str) and not reference.strip():
            qa += 1
            continue
        if not isinstance(reference, str):
            raise ValueError(f"{where}: alter must be a string")
        keywords = record.get("keywords")
        if not isinstance(keywords, list) or not keywords or not all(
            isinstance(word, str) and word.strip() for word in keywords
        ):
            raise ValueError(f"{where}: navigation reminders require a non-empty keywords array")
        frame_path = record.get("frame_path")
        if not isinstance(frame_path, str) or not frame_path.strip():
            raise ValueError(f"{where}: expected a non-empty frame_path")
        folder = Path(frame_path)
        if folder.is_absolute() or ".." in folder.parts:
            raise ValueError(f"{where}: frame_path must be relative to the frame root")
        image = next((candidate for suffix in ("jpg", "jpeg", "png")
                      if (candidate := image_root / folder / f"{frame_index}.{suffix}").is_file()), None)
        if image is None:
            if skip_missing:
                missing += 1
                continue
            raise ValueError(f"{where}: no frame {frame_index}.jpg/.jpeg/.png in {image_root / folder}")
        rows.append({
            "prompt": [{"role": "user", "content": [
                {"type": "image", "text": None}, {"type": "text", "text": PROMPT},
            ]}],
            "image": str(image.resolve()),
            "solution": reference.strip(),
            "keywords": keywords,
        })
        if limit is not None and len(rows) == limit:
            break
    if not rows:
        raise ValueError(f"{path}: no usable navigation reminders ({qa} without reminders, {missing} without frames)")
    return rows, {"reminders": len(rows), "without_reminder": qa, "missing_frame": missing}


def _positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def _positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_path", type=Path, default=REPO_ROOT / "wad_dataset/train_withkey.json")
    parser.add_argument("--image_root", type=Path, default=REPO_ROOT / "wad_dataset/src_data")
    parser.add_argument("--eval_dataset_path", type=Path, help="Optional keyword-annotated validation split")
    parser.add_argument("--eval_image_root", type=Path, help="Defaults to --image_root")
    parser.add_argument("--frame_index", type=_positive_int, default=8)
    parser.add_argument("--skip_missing_frames", action="store_true")
    parser.add_argument("--max_train_samples", type=_positive_int)
    parser.add_argument("--max_eval_samples", type=_positive_int)
    parser.add_argument("--check_data", action="store_true", help="Check annotations and frame paths without models")
    parser.add_argument("--model_name_or_path", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--ppl_model", default="gpt2")
    parser.add_argument("--text_encoder", default="openai/clip-vit-base-patch32")
    parser.add_argument("--reward_device", choices=("auto", "cpu"), default="auto")
    parser.add_argument("--target_words", type=_positive_int, default=20)
    parser.add_argument("--simplicity_max_reward", type=float, default=1.0)
    parser.add_argument("--ngram_order", type=_positive_int, default=1)
    parser.add_argument("--keyword_threshold", type=float, default=0.9)
    parser.add_argument("--reward_version", choices=("v1", "v2"), default="v1",
                        help="v1: paper formulas; v2: all rewards normalized to [0,1] with redundancy penalty")
    parser.add_argument("--reward_weights", default=None,
                        help="comma-separated weights for simplicity,fluency,accuracy,keywords (v2 default: 0.3,0.1,0.5,0.1)")
    parser.add_argument("--output_dir", default="outputs/walkvlm-lr-grpo")
    parser.add_argument("--resume_from_checkpoint")
    parser.add_argument("--num_generations", type=_positive_int, default=4)
    parser.add_argument("--max_completion_length", type=_positive_int, default=128)
    parser.add_argument("--max_prompt_length", type=_positive_int, help="Reject expanded prompts beyond this limit; do not truncate")
    parser.add_argument("--max_pixels", type=_positive_int, default=401408)
    parser.add_argument("--min_pixels", type=_positive_int, default=3136)
    parser.add_argument("--gradient_accumulation_steps", type=_positive_int, default=1)
    parser.add_argument("--gradient_checkpointing", action="store_true")
    parser.add_argument("--learning_rate", type=_positive_float, default=1e-6)
    parser.add_argument("--num_train_epochs", type=_positive_float, default=1.0)
    parser.add_argument("--max_steps", type=_positive_int, help="Override the epoch count")
    parser.add_argument("--logging_steps", type=_positive_int, default=1)
    parser.add_argument("--save_steps", type=_positive_int, default=100)
    parser.add_argument("--eval_steps", type=_positive_int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--bf16", action="store_true")
    precision.add_argument("--use_cpu", action="store_true")
    return parser


def build_reward_callbacks(args, device) -> list[RewardFunc]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, CLIPTextModelWithProjection

    reward_device = torch.device("cpu") if args.reward_device == "cpu" else device
    ppl_tokenizer = AutoTokenizer.from_pretrained(args.ppl_model)
    ppl_model = AutoModelForCausalLM.from_pretrained(args.ppl_model).to(reward_device).eval()
    text_tokenizer = AutoTokenizer.from_pretrained(args.text_encoder)
    text_model: CLIPTextModelWithProjection = CLIPTextModelWithProjection.from_pretrained(args.text_encoder)
    torch.nn.Module.to(text_model, device=reward_device)
    text_model.eval()

    @lru_cache(maxsize=4096)
    def encode(text):
        if not text.strip():
            return torch.zeros(text_model.config.projection_dim)
        tokens = text_tokenizer(text, return_tensors="pt", truncation=True, return_token_type_ids=False,
                                max_length=text_model.config.max_position_embeddings).to(reward_device)
        with torch.no_grad():
            vector = text_model(**tokens).text_embeds[0].float()
            return torch.nn.functional.normalize(vector, dim=0).cpu()

    def cosine(left, right):
        return float(torch.dot(left, right).clamp(-1, 1))

    if args.reward_version == "v2":
        return [
            make_simplicity_reward_v2(target_words=args.target_words, max_reward=args.simplicity_max_reward),
            make_fluency_reward_v2(ppl_model, ppl_tokenizer, ngram_order=args.ngram_order),
            make_accuracy_reward_v2(encode, cosine),
            make_keywords_reward_v2(encode, cosine, threshold=args.keyword_threshold),
        ]
    return [
        make_simplicity_reward(target_words=args.target_words, max_reward=args.simplicity_max_reward),
        make_fluency_reward(ppl_model, ppl_tokenizer, ngram_order=args.ngram_order),
        make_accuracy_reward(encode, cosine),
        make_keywords_reward(encode, cosine, threshold=args.keyword_threshold),
    ]


def parse_reward_weights(text, version):
    if text is None:
        return [0.3, 0.1, 0.5, 0.1] if version == "v2" else None
    try:
        weights = [float(x) for x in text.split(",")]
    except ValueError as exc:
        raise ValueError("--reward_weights must be comma-separated floats") from exc
    if len(weights) != 4 or not all(math.isfinite(w) and w >= 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("--reward_weights needs 4 non-negative finite numbers with positive sum")
    return weights


def train(args, train_rows, eval_rows):
    from transformers import set_seed

    datasets = import_module("datasets")
    trl = import_module("trl")
    from .trainer import Qwen2VLGRPOTrainer

    config = trl.GRPOConfig(
        output_dir=args.output_dir,
        model_init_kwargs={"torch_dtype": "bfloat16"} if args.bf16 else None,
        bf16=args.bf16,
        use_cpu=args.use_cpu,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps if args.max_steps is not None else -1,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        eval_strategy="steps" if eval_rows else "no",
        eval_steps=args.eval_steps if eval_rows else None,
        seed=args.seed,
        report_to=[],
    )
    set_seed(args.seed)
    trainer = Qwen2VLGRPOTrainer(
        model=args.model_name_or_path,
        args=config,
        reward_funcs=build_reward_callbacks(args, config.device),
        train_dataset=datasets.Dataset.from_list(train_rows).cast_column("image", datasets.Image()),
        eval_dataset=(datasets.Dataset.from_list(eval_rows).cast_column("image", datasets.Image())
                      if eval_rows else None),
        max_pixels=args.max_pixels,
        min_pixels=args.min_pixels,
        reward_weights=parse_reward_weights(args.reward_weights, args.reward_version),
    )
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output_dir)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.num_generations < 2:
        parser.error("--num_generations must be at least 2")
    if not (math.isfinite(args.simplicity_max_reward) and 0 < args.keyword_threshold <= 1):
        parser.error("reward parameters require a finite simplicity maximum and a keyword threshold in (0, 1]")
    if args.min_pixels > args.max_pixels:
        parser.error("--min_pixels must not exceed --max_pixels")
    if args.eval_image_root and not args.eval_dataset_path:
        parser.error("--eval_image_root requires --eval_dataset_path")
    try:
        options = {"frame_index": args.frame_index, "skip_missing": args.skip_missing_frames}
        train_rows, train_stats = load_navigation_rows(args.dataset_path, args.image_root,
                                                       limit=args.max_train_samples, **options)
        eval_rows, eval_stats = (None, None)
        if args.eval_dataset_path:
            eval_rows, eval_stats = load_navigation_rows(args.eval_dataset_path, args.eval_image_root or args.image_root,
                                                         limit=args.max_eval_samples, **options)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if os.environ.get("RANK", "0") == "0":
        print(json.dumps({"train": train_stats, "eval": eval_stats}), flush=True)
    if not args.check_data:
        train(args, train_rows, eval_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
