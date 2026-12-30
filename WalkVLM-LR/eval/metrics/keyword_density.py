"""Keyword density for WalkVLM-LR reminder predictions (CLIP text similarity).

Reproduces ``calculate_keyword_density`` of the released ``WalkVLM-LR/test.py``:

1. strip punctuation and lowercase the generated reminder;
2. build the token set from unique whitespace words **plus** their 2-grams;
3. embed every token and every reference keyword with CLIP's text encoder;
4. count a token once if its cosine similarity to **any** keyword is >= 0.9;
5. density = matched tokens / total tokens.

The original called ``CLIPProcessor``/``get_text_features`` once per token and
used ``sklearn.metrics.pairwise.cosine_similarity``; here tokens are embedded in
batches and the cosine is computed with NumPy, which gives the same numbers
without the scikit-learn dependency.

Usage
-----
    # keywords come from the prediction records themselves
    python3 WalkVLM-LR/eval/metrics/keyword_density.py eval/test_alter_preds.shard*.jsonl

    # WAD test_alter.json carries no keywords: join them by frame_path
    python3 WalkVLM-LR/eval/metrics/keyword_density.py eval/test_alter_preds.shard*.jsonl --keywords_file wad_dataset/test_alter_withkey.json --clip_model WalkVLM-LR/checkpoint/clip --out eval/keyword_density.json

Input
-----
JSON Lines prediction files from ``eval/run_inference.py``. Keywords are read
from ``--keywords_field`` (default ``keywords``) on each record; records without
it fall back to ``--keywords_file`` (JSON array or JSON Lines), matched on
``frame_path``. Records with no keywords at all are skipped and counted.

Output
------
    {"keyword_density": 0.23, "threshold": 0.9, "scored": 1007,
     "skipped": {"missing_prediction": 0, "missing_keywords": 0}}

Requires
--------
    pip install 'transformers' 'torch' 'numpy'
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

METRICS_DIR = Path(__file__).resolve().parent
EVAL_DIR = METRICS_DIR.parent
REPO_ROOT = EVAL_DIR.parents[1]
DEFAULT_CLIP = REPO_ROOT / "WalkVLM-LR/checkpoint/clip"
DEFAULT_PRED_FIELD = "prediction"
DEFAULT_KEYWORDS_FIELD = "keywords"
DEFAULT_THRESHOLD = 0.9

_PUNCTUATION = re.compile(r"[^\w\s]")


def read_records(path):
    """Yield ``(1-based number, record)`` for a JSON array or JSON Lines file."""
    with Path(path).open(encoding="utf-8") as stream:
        first = ""
        for line in stream:
            if line.strip():
                first = line
                break
        else:
            raise ValueError("empty file")
        stream.seek(0)
        if first.lstrip().startswith("["):
            yield from enumerate(json.load(stream), start=1)
        else:
            for number, line in enumerate(stream, start=1):
                if line.strip():
                    try:
                        yield number, json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"line {number}: {exc.msg}") from exc


def normalize(text):
    """Lowercase and drop punctuation, as the original metric does."""
    return _PUNCTUATION.sub("", text.lower())


def candidate_tokens(text):
    """Unique words plus 2-grams of the normalized text, in deterministic order.

    ``nltk.util.ngrams(text.split(), 2)`` joined by spaces is the 2-gram half of
    the original token set; the word half is ``set(text.split())``.
    """
    words = normalize(text).split()
    if not words:
        return []
    tokens = set(words)
    tokens.update(" ".join(words[i:i + 2]) for i in range(len(words) - 1))
    return sorted(tokens)


def make_clip_encoder(model_path=DEFAULT_CLIP, device=None, batch_size=64):
    """Return ``encode(texts) -> (n, dim) L2-normalized CLIP text embeddings."""
    import torch
    from transformers import CLIPModel, CLIPProcessor

    processor = CLIPProcessor.from_pretrained(str(model_path))
    model = CLIPModel.from_pretrained(str(model_path)).eval()
    if device is not None:
        model.to(device)

    def encode(texts):
        chunks = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                inputs = processor(text=batch, return_tensors="pt", padding=True, truncation=True)
                inputs = {key: value.to(model.device) for key, value in inputs.items()}
                features = model.get_text_features(**inputs)
                chunks.append(features.float().cpu().numpy())
        matrix = np.concatenate(chunks, axis=0)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.clip(norms, 1e-12, None)

    return encode


def keyword_density(text, keywords, encode, threshold=DEFAULT_THRESHOLD):
    """Fraction of candidate tokens that match at least one reference keyword."""
    tokens = candidate_tokens(text)
    terms = [term for term in keywords if isinstance(term, str) and term.strip()]
    if not tokens or not terms:
        return 0.0
    similarity = encode(tokens) @ encode(terms).T
    matched = int((similarity >= threshold).any(axis=1).sum())
    return matched / len(tokens)


def load_keyword_table(path, keywords_field=DEFAULT_KEYWORDS_FIELD):
    """Map ``frame_path`` -> keyword list from a WAD-style annotation file."""
    table = {}
    for number, record in read_records(path):
        if not isinstance(record, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        key = record.get("frame_path")
        keywords = record.get(keywords_field)
        if isinstance(key, str) and key and isinstance(keywords, list):
            table[key] = keywords
    if not table:
        raise ValueError(f"{path}: no rows with frame_path and {keywords_field!r}")
    return table


def evaluate(paths, encode, keywords_file=None, pred_field=DEFAULT_PRED_FIELD,
             keywords_field=DEFAULT_KEYWORDS_FIELD, threshold=DEFAULT_THRESHOLD):
    """Mean keyword density over all scorable records of ``paths``."""
    table = load_keyword_table(keywords_file, keywords_field) if keywords_file else {}
    skipped = {"missing_prediction": 0, "missing_keywords": 0}
    total = 0.0
    scored = 0
    for path in paths:
        for number, record in read_records(path):
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            prediction = record.get(pred_field)
            if not isinstance(prediction, str) or not prediction.strip():
                skipped["missing_prediction"] += 1
                continue
            keywords = record.get(keywords_field)
            if not isinstance(keywords, list) or not keywords:
                keywords = table.get(record.get("frame_path"))
            if not isinstance(keywords, list) or not keywords:
                skipped["missing_keywords"] += 1
                continue
            total += keyword_density(prediction, keywords, encode, threshold)
            scored += 1
    if not scored:
        raise ValueError(
            "no scorable records; pass --keywords_file when the predictions carry "
            f"no {keywords_field!r} field (skipped {skipped})"
        )
    return {"keyword_density": total / scored, "threshold": threshold,
            "scored": scored, "skipped": skipped}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Mean CLIP-based keyword density for WalkVLM-LR predictions.",
        epilog=__doc__.split("Usage", 1)[-1].split("Input", 1)[0].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("preds", nargs="+", type=Path,
                        help="JSON Lines prediction files from eval/run_inference.py")
    parser.add_argument("--keywords_file", type=Path,
                        help="WAD annotation file with frame_path + keywords, joined on frame_path")
    parser.add_argument("--pred_field", default=DEFAULT_PRED_FIELD,
                        help=f"generated text field (default: {DEFAULT_PRED_FIELD})")
    parser.add_argument("--keywords_field", default=DEFAULT_KEYWORDS_FIELD,
                        help=f"keyword list field (default: {DEFAULT_KEYWORDS_FIELD})")
    parser.add_argument("--clip_model", type=Path, default=DEFAULT_CLIP,
                        help=f"CLIP directory (default: {DEFAULT_CLIP})")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                        help=f"cosine threshold (default: {DEFAULT_THRESHOLD})")
    parser.add_argument("--device", help="torch device for CLIP (default: model default)")
    parser.add_argument("--batch_size", type=int, default=64, help="CLIP text batch size")
    parser.add_argument("--out", type=Path, help="also write the JSON report to this path")
    args = parser.parse_args(argv)

    try:
        encode = make_clip_encoder(args.clip_model, args.device, args.batch_size)
        report = evaluate(args.preds, encode, args.keywords_file, args.pred_field,
                          args.keywords_field, args.threshold)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")
    text = json.dumps(report, ensure_ascii=False, sort_keys=True)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
