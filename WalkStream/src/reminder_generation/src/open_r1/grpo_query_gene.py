# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import math
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache, partial, update_wrapper
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image
from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser

from src.open_r1.keyword_labels import MODES, resolve_keywords
from src.open_r1.reward_utils import (
    completion_text,
    compute_perplexity,
    fluency_score,
    keyword_density,
    score_accuracy_rows,
    score_keyword_rows,
    simplicity_score,
)


@dataclass
class GRPOScriptArguments(ScriptArguments):
    """Script arguments for the GRPO training script."""

    reward_funcs: list[str] = field(
        default_factory=lambda: ['simplicity', 'fluency', 'accuracy', 'keywords'],
        metadata={"help": "Rewards: simplicity, fluency, accuracy (legacy alias: sematic), keywords, "
                          "exact_match, format, length, include_tags."},
    )
    target_words: int = field(
        default=20,
        metadata={"help": "Positive target word count for the simplicity reward."},
    )
    simplicity_max_reward: float = field(
        default=1.0,
        metadata={"help": "Finite maximum score for the simplicity reward."},
    )
    ngram_order: int = field(
        default=1,
        metadata={"help": "Positive n-gram order for the fluency reward."},
    )
    keyword_threshold: float = field(
        default=0.9,
        metadata={"help": "Minimum keyword cosine similarity in (0, 1]."},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )
    freeze_llm: bool = field(
        default=False,
        metadata={"help": "Whether to freeze the LLM parameters during training"},
    )
    freeze_vision: bool = field(
        default=True,
        metadata={"help": "Whether to freeze the vision model parameters during training"},
    )
    dataset_prefix: str = field(
        default="",
        metadata={"help": "Optional prefix prepended to relative dataset and image paths for backward compatibility."}
    )
    dataset_path: str = field(
        default=".",
        metadata={"help": "Path to the dataset root directory or the training annotation file."}
    )
    keyword_source: str = field(
        default="annotated",
        metadata={"choices": MODES, "help": "Require explicit labels, or opt into reference-text inference."},
    )
    dataset_val_path: Optional[str] = field(
        default=None,
        metadata={"help": "Optional path to the evaluation annotation file. If omitted, the script will try to auto-detect one."}
    )
    image_root: Optional[str] = field(
        default=None,
        metadata={"help": "Optional directory that contains frame folders referenced by frame_path for training."}
    )
    eval_image_root: Optional[str] = field(
        default=None,
        metadata={"help": "Optional directory that contains evaluation frame folders. Defaults to image_root when omitted."}
    )
    cache_filename: str = field(
        default="cache_qwen2vl.pt",
        metadata={"help": "Name of the per-frame cache file stored alongside each key frame."}
    )
    disable_cache: bool = field(
        default=False,
        metadata={"help": "Disable loading per-frame cache files and fall back to random cache tensors."}
    )

    def __post_init__(self):
        if not isinstance(self.target_words, int) or self.target_words < 1:
            raise ValueError("target_words must be a positive integer")
        if not math.isfinite(self.simplicity_max_reward):
            raise ValueError("simplicity_max_reward must be finite")
        if not isinstance(self.ngram_order, int) or self.ngram_order < 1:
            raise ValueError("ngram_order must be a positive integer")
        if not 0 < self.keyword_threshold <= 1:
            raise ValueError("keyword_threshold must be in (0, 1]")


def simplicity_reward(completions, *, target_words=20, max_reward=1.0, **kwargs):
    return [simplicity_score(completion_text(completion), target_words, max_reward)
            for completion in completions]


@lru_cache(maxsize=1)
def load_gpt2_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = os.getenv("WALKSTREAM_GPT2_MODEL", "gpt2")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path).eval()
    return model, tokenizer


def fluency_reward(completions, *, ngram_order=1, **kwargs):
    rewards = []
    for text in map(completion_text, completions):
        if not text.strip():
            rewards.append(0.0)
        else:
            perplexity = compute_perplexity(text, *load_gpt2_model())
            rewards.append(fluency_score(text, perplexity, ngram_order))
    return rewards


@lru_cache(maxsize=1)
def load_clip_model():
    from transformers import AutoTokenizer, CLIPTextModelWithProjection

    model_path = os.getenv("WALKSTREAM_CLIP_MODEL", "openai/clip-vit-base-patch32")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = CLIPTextModelWithProjection.from_pretrained(model_path).eval()
    return model, tokenizer


@lru_cache(maxsize=4096)
def encode_text_with_clip(text):
    """Share normalized CPU embeddings across Accuracy and keyword comparisons."""
    model, tokenizer = load_clip_model()
    if not text.strip():
        return torch.zeros(model.config.projection_dim, dtype=torch.float32)
    tokens = tokenizer(
        text, return_tensors="pt", truncation=True, return_token_type_ids=False,
        max_length=model.config.max_position_embeddings,
    ).to(model.device)
    with torch.no_grad():
        vector = model(**tokens).text_embeds[0].float()
        return torch.nn.functional.normalize(vector, dim=0).cpu()


def clip_cosine(left, right):
    return float(torch.dot(left, right).clamp(-1, 1))


def accuracy_reward(completions, solution, **kwargs):
    return score_accuracy_rows(completions, solution, encode_text_with_clip, clip_cosine)


def keywords_reward(completions, solution=None, *, keywords=None, threshold=0.9, **kwargs):
    """Score each completion against its own sample's keyword phrases only."""
    def density(text, phrases):
        return keyword_density(text, phrases, encode_text_with_clip, clip_cosine, threshold)

    return score_keyword_rows(completions, keywords, density)


def include_tags_reward(completions, solution, **kwargs):
    """Reward function that checks if the completion include solution tags"""
    if isinstance(completions[0],str):
        contents = [completion for completion in completions]
    else:
        contents = [completion[0]["content"] for completion in completions]
    
    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol in zip(contents, solution):
        reward = 0.0
        
        tags = [item for item in sol.replace('<answer>', '').replace('</answer>', '').split('#') if item != '']
        len_sol = len(tags)
        
        include_cnt = 0
        for tag in tags:
            if '<answer>' in content: 
                reward_answer = 0.05
                post_content = content.split('<answer>')[-1]
                
                if tag not in ['', ' '] and tag in post_content:
                    include_cnt += 1
            
            else:
                reward_answer = 0.0
                break
                
        reward = min(1.0, include_cnt/len_sol + reward_answer)
        rewards.append(reward)
        
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            # local_rank = int(os.getenv("LOCAL_RANK", 0))
            with open(log_path, "a") as f:
                f.write(f"------------- {current_time} include_tags_reward reward: {reward} -------------\n")
                f.write(f"Content: {content}\n")
                f.write(f"Solution: {sol}\n")
                
    return rewards
    

def exact_match_reward(completions, solution, **kwargs):
    """Legacy symbolic verification, exact text matching, and option-letter matching."""
    try:
        from math_verify import parse, verify
    except ImportError:
        parse = verify = None

    rewards = []
    current_time = datetime.now().strftime("%d-%H-%M-%S-%f")
    for content, sol in zip(map(completion_text, completions), solution):
        reward = 0.0
        if verify is not None:
            try:
                if float(verify(parse(content), parse(sol))) > 0:
                    reward = 1.0
            except Exception:
                pass  # Continue to string matching if symbolic verification fails.

        if reward == 0.0 and isinstance(sol, str):
            sol_match = re.search(r'<answer>(.*?)</answer>', sol)
            ground_truth = sol_match.group(1).strip() if sol_match else sol.strip()
            content_match = re.search(r'<answer>(.*?)</answer>', content)
            student_answer = content_match.group(1).strip() if content_match else content.strip()
            letters = re.findall(r'(?:^|\s|\[|\()([A-H])(?:\s|\]|\)|$)', student_answer)
            if student_answer == ground_truth or (letters and letters[-1] == ground_truth):
                reward = 1.0

        rewards.append(reward)
        if os.getenv("DEBUG_MODE") == "true":
            log_path = os.getenv("LOG_PATH")
            with open(log_path, "a") as f:
                f.write(f"------------- {current_time} Exact match reward: {reward} -------------\n")
                f.write(f"Content: {content}\n")
                f.write(f"Solution: {sol}\n")
    return rewards


def length_reward(completions, **kwargs):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_args.model_name_or_path)
    rewards = []
    for completion in completions:
        if isinstance(completions[0],str):
            rewards.append(len(processor.tokenizer(completion)['input_ids']) * 0.001)
        else:
            rewards.append(len(processor.tokenizer(completion[0]["content"])['input_ids']) * 0.001)
    return rewards

def format_reward(completions, **kwargs):
    """Reward function that checks if the completion has a specific format."""
    pattern = r"<think>.*?</think>\s*<answer>.*?</answer>"
    if isinstance(completions[0],str):
        completion_contents = ["<think>" + completion for completion in completions]
    else:
        completion_contents = [completion[0]["content"] for completion in completions]
    matches = [re.fullmatch(pattern, content, re.DOTALL) for content in completion_contents]
    return [1.0 if match else 0.0 for match in matches]


# cache #
# -------- 新增：cache 配置（先随机，后续你改成从路径加载即可）--------
CACHE_TOKENS = 120        # K
CACHE_DIM = 1536         # 必须与视觉特征 hidden_size 一致
CACHE_INIT = "randn"     # "randn" | "zeros" | "xavier_uniform"
# ------------------------------------------------------------

def _make_random_cache(K, D, device="cpu", dtype=torch.float32):
    if CACHE_INIT == "randn":
        x = torch.randn(K, D, device=device, dtype=dtype)
    elif CACHE_INIT == "zeros":
        x = torch.zeros(K, D, device=device, dtype=dtype)
    elif CACHE_INIT == "xavier_uniform":
        x = torch.empty(K, D, device=device, dtype=dtype)
        torch.nn.init.xavier_uniform_(x)
    else:
        raise ValueError(f"Unknown CACHE_INIT: {CACHE_INIT}")
    return x


def load_cache_from_pt(pt_path, device="cpu", dtype=torch.float32):
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"找不到指定的 .pt 文件: {pt_path}")

    # 加载数据
    try:
        data = torch.load(pt_path, map_location=device)
    except Exception as e:
        raise RuntimeError(f"加载 {pt_path} 出错: {e}")

    # 兼容多种保存格式：dict 或直接是 Tensor
    if isinstance(data, torch.Tensor):
        tensor = data
    elif isinstance(data, dict):
        # 默认从 "final_tokens" 读取
        if "final_tokens" in data:
            tensor = data["final_tokens"]
        else:
            # 自动寻找第一个 Tensor 键
            tensor_keys = [k for k, v in data.items() if isinstance(v, torch.Tensor)]
            if not tensor_keys:
                raise ValueError(f"{pt_path} 中未找到任何 Tensor 类型的键。")
            tensor = data[tensor_keys[0]]
    else:
        raise TypeError(f"{pt_path} 中的内容类型不受支持：{type(data)}")

    # 转换 dtype 并移动到目标设备
    tensor = tensor.to(device=device, dtype=dtype)

    return tensor



DEFAULT_USER_MESSAGE = (
    "Given the input image, generate a clear and concise navigation prompt for visually impaired individuals. "
    "The prompt should: 1. Identify key elements in the environment (e.g., obstacles, landmarks, pedestrians, vehicles). "
    "2. Use clear directional terms (e.g., left, right, front, or clock directions like 1 o'clock). "
    "3. Provide specific details about objects (e.g., shape, size, material, distance). "
    "4. Include action suggestions (e.g., avoid, move forward, turn left). "
    "5. Prioritize safety and clarity. Output Prompt:"
)

TRAIN_ANNOTATION_PATTERNS = (
    "train*.jsonl",
    "train*.json",
    "*train*.jsonl",
    "*train*.json",
)
EVAL_ANNOTATION_PATTERNS = (
    "test*.jsonl",
    "test*.json",
    "val*.jsonl",
    "val*.json",
    "eval*.jsonl",
    "eval*.json",
    "*test*.jsonl",
    "*test*.json",
    "*val*.jsonl",
    "*val*.json",
    "*eval*.jsonl",
    "*eval*.json",
)


def _unique_items(items):
    unique_items = []
    seen = set()
    for item in items:
        text = str(item).strip()
        if text and text not in seen:
            seen.add(text)
            unique_items.append(text)
    return unique_items


def _resolve_user_path(path_str: Optional[str], prefix: str = "") -> Optional[Path]:
    if not path_str:
        return None
    path = Path(path_str).expanduser()
    if not path.is_absolute() and prefix:
        prefixed = Path(prefix).expanduser() / path
        if prefixed.exists():
            path = prefixed
    return path


def _find_annotation_file(root: Path, patterns: tuple[str, ...], exclude: Optional[Path] = None) -> Optional[Path]:
    excluded = exclude.resolve() if exclude and exclude.exists() else None
    for pattern in patterns:
        for candidate in sorted(root.rglob(pattern)):
            if not candidate.is_file():
                continue
            if excluded and candidate.resolve() == excluded:
                continue
            return candidate
    return None


def _resolve_image_root(explicit_root: Optional[str], dataset_root: Path, dataset_prefix: str = "", prefer_eval: bool = False) -> Path:
    explicit_path = _resolve_user_path(explicit_root, dataset_prefix)
    if explicit_path is not None:
        if not explicit_path.is_dir():
            raise ValueError(f'Image root does not exist or is not a directory: {explicit_path}')
        return explicit_path

    preferred_names = ["test_data4", "test_data", "src_data4", "src_data", "keyframes", "frames", "images"]
    if not prefer_eval:
        preferred_names = ["src_data4", "src_data", "keyframes", "frames", "images", "test_data4", "test_data"]

    # Prefer the actual frame directory to avoid a recursive search for every annotation.
    candidates = []
    for base in (dataset_root, dataset_root.parent):
        for name in preferred_names:
            candidates.append(base / name)
            candidates.append(base / "wad_dataset" / name)
            candidates.append(base / "WRD" / name)

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    return dataset_root


def _resolve_image_path(frame_path: str, image_root: Path, dataset_root: Path) -> Optional[Path]:
    frame_rel = Path(str(frame_path).strip("/"))
    candidate_bases = _unique_items([
        image_root,
        dataset_root,
        dataset_root.parent,
        image_root.parent if image_root != image_root.parent else image_root,
    ])

    for base in candidate_bases:
        base = Path(base)
        for suffix in (frame_rel / "8.jpg", frame_rel / "8.jpeg", frame_rel / "8.png"):
            candidate = base / suffix
            if candidate.exists():
                return candidate

    frame_pattern = frame_rel.as_posix().rstrip("/")
    for base in candidate_bases:
        base = Path(base)
        if not base.exists():
            continue
        for ext in ("jpg", "jpeg", "png"):
            matches = sorted(base.glob(f"**/{frame_pattern}/8.{ext}"))
            if matches:
                return matches[0]
    return None


def _load_annotation_records(annotation_path: Path) -> list[dict[str, Any]]:
    import json

    with open(annotation_path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            f.seek(0)
            return [json.loads(line) for line in f if line.strip()]

    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if 'frame_path' in data:
            return [data]
        for key in ("data", "items", "annotations", "samples", "train", "test"):
            value = data.get(key)
            if isinstance(value, list):
                return value
    raise ValueError(f"Unsupported annotation format: {annotation_path}")


def _extract_reminder_text(example: dict[str, Any]) -> Optional[str]:
    for key in ("reminder", "alter", "answer", "caption"):
        value = example.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _load_cache_for_image(image_path: Path, cache_filename: str, disable_cache: bool):
    if not disable_cache:
        cache_path = image_path.parent / cache_filename
        if cache_path.exists():
            try:
                return load_cache_from_pt(str(cache_path))
            except Exception as exc:
                print(f"Failed to load cache from {cache_path}: {exc}. Falling back to random cache.")
    return _make_random_cache(CACHE_TOKENS, CACHE_DIM)


def _make_conversation(example: dict[str, Any], image_root: Path, dataset_root: Path, script_args: GRPOScriptArguments):
    reminder_text = _extract_reminder_text(example)
    frame_path = example.get("frame_path")
    if reminder_text is None or frame_path is None:
        return None

    image_path = _resolve_image_path(str(frame_path), image_root, dataset_root)
    if image_path is None:
        return None

    if 'keywords' in script_args.reward_funcs:
        keywords, keyword_source = resolve_keywords(example, script_args.keyword_source)
    else:
        keywords, keyword_source = [], 'disabled'
    cache_embeds = _load_cache_for_image(image_path, script_args.cache_filename, script_args.disable_cache)
    with Image.open(image_path).convert("RGB") as pil_image:
        image = pil_image.copy()

    return {
        "image": image,
        "image_path": str(image_path),
        "cache_embeds": cache_embeds,
        "keyword_source": keyword_source,
        "prompt": [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "keywords": keywords},
                    {"type": "text", "text": DEFAULT_USER_MESSAGE},
                ],
            },
        ],
        "solution": f"<answer>{reminder_text}</answer>",
    }


def _resolve_dataset_layout(script_args: GRPOScriptArguments):
    dataset_path = _resolve_user_path(script_args.dataset_path, script_args.dataset_prefix)
    if dataset_path is None:
        raise ValueError("dataset_path is required.")

    eval_dataset_path = _resolve_user_path(script_args.dataset_val_path, script_args.dataset_prefix)
    if dataset_path.is_dir():
        dataset_root = dataset_path
        train_annotation = _find_annotation_file(dataset_root, TRAIN_ANNOTATION_PATTERNS)
        eval_annotation = eval_dataset_path or _find_annotation_file(dataset_root, EVAL_ANNOTATION_PATTERNS)
    else:
        dataset_root = dataset_path.parent
        train_annotation = dataset_path
        eval_annotation = eval_dataset_path or _find_annotation_file(dataset_root, EVAL_ANNOTATION_PATTERNS, exclude=train_annotation)

    if train_annotation is None or not train_annotation.exists():
        raise FileNotFoundError(
            f"Could not locate a training annotation file from dataset_path={script_args.dataset_path}."
        )

    train_image_root = _resolve_image_root(script_args.image_root, dataset_root, script_args.dataset_prefix, prefer_eval=False)
    eval_image_root = _resolve_image_root(script_args.eval_image_root or script_args.image_root, dataset_root, script_args.dataset_prefix, prefer_eval=True)
    return dataset_root, train_annotation, eval_annotation, train_image_root, eval_image_root


def _build_dataset(records: list[dict[str, Any]], image_root: Path, dataset_root: Path, script_args: GRPOScriptArguments):
    dataset = []
    sources = {}
    for number, sample in enumerate(records, 1):
        try:
            conversation = _make_conversation(sample, image_root, dataset_root, script_args)
        except ValueError as error:
            raise ValueError(f'annotation row {number}: {error}') from error
        if conversation is not None:
            source = conversation.pop('keyword_source')
            sources[source] = sources.get(source, 0) + 1
            dataset.append(conversation)
    if not dataset:
        raise ValueError('No usable reminder/image pairs; check the split, frame_path and --image_root.')
    print(f'Prepared {len(dataset)}/{len(records)} rows; keyword sources: {sources}')
    return dataset


reward_funcs_registry = {
    "simplicity": simplicity_reward,
    "fluency": fluency_reward,
    "accuracy": accuracy_reward,
    "sematic": accuracy_reward,
    "keywords": keywords_reward,
    "exact_match": exact_match_reward,
    "format": format_reward,
    "length": length_reward,
    "include_tags": include_tags_reward,
}


def build_reward_callbacks(script_args):
    options = {
        "simplicity": {"target_words": script_args.target_words, "max_reward": script_args.simplicity_max_reward},
        "fluency": {"ngram_order": script_args.ngram_order},
        "keywords": {"threshold": script_args.keyword_threshold},
    }
    callbacks = []
    has_accuracy = False
    for name in script_args.reward_funcs:
        if name in ("accuracy", "sematic"):
            if has_accuracy:
                continue
            has_accuracy = True
        callback = reward_funcs_registry[name]
        if name in options:
            callback = update_wrapper(partial(callback, **options[name]), callback)
        callbacks.append(callback)
    return callbacks


def main(script_args, training_args, model_args):
    reward_funcs = build_reward_callbacks(script_args)

    from src.open_r1.trainer.grpo_trainer_cache import Qwen2VLGRPOTrainer

    dataset_root, train_annotation, eval_annotation, train_image_root, eval_image_root = _resolve_dataset_layout(script_args)
    print(f"Training annotations: {train_annotation}")
    print(f"Evaluation annotations: {eval_annotation}")
    print(f"Training image root: {train_image_root}")
    print(f"Evaluation image root: {eval_image_root}")

    train_records = _load_annotation_records(train_annotation)
    train_dataset = _build_dataset(train_records, train_image_root, dataset_root, script_args)

    eval_dataset = None
    if training_args.eval_strategy != "no" and eval_annotation is not None:
        eval_records = _load_annotation_records(eval_annotation)
        eval_dataset = _build_dataset(eval_records, eval_image_root, dataset_root, script_args)

    dataset = {
        "train": train_dataset,
        "test": eval_dataset or [],
    }
    trainer_cls = Qwen2VLGRPOTrainer

    train_split = script_args.dataset_train_split if script_args.dataset_train_split in dataset else "train"
    eval_split = script_args.dataset_test_split if script_args.dataset_test_split in dataset else "test"

    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        args=training_args,
        train_dataset=dataset[train_split],
        eval_dataset=dataset[eval_split] if training_args.eval_strategy != "no" else None,
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
    )

    if script_args.freeze_vision:
        trainer.model.visual.requires_grad_ = False
    elif script_args.freeze_llm:
        trainer.model.model.requires_grad_ = False

    trainer.train()
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    print(script_args)
    print(training_args)
    print(model_args)

    main(script_args, training_args, model_args)
