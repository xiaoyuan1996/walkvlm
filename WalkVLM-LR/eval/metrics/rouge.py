"""ROUGE-1 / ROUGE-2 / ROUGE-L for WalkVLM-LR reminder predictions.

Reproduces the ROUGE block of the released ``WalkVLM-LR/test.py``::

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    scores = scorer.score(reference, generated)          # reference = the `alter` label
    total_rouge1 += scores["rouge1"].fmeasure           # ... same for rouge2 / rougeL

The reported number is the mean ``fmeasure`` over the split. The original script
divided by ``len(dataset)`` even when rows were skipped; here the denominator is
the number of rows that were actually scored, and ``skipped`` reports the rest.

Usage
-----
    python3 WalkVLM-LR/eval/metrics/rouge.py eval/test_alter_preds.shard*.jsonl

    python3 WalkVLM-LR/eval/metrics/rouge.py eval/test_alter_preds.shard0.jsonl --out eval/rouge.json

    # score a different field pair (defaults: reference / prediction)
    python3 WalkVLM-LR/eval/metrics/rouge.py preds.jsonl --ref_field alter --pred_field prediction --no_stemmer

Input
-----
One or more JSON Lines files as written by ``eval/run_inference.py`` (a JSON array
is also accepted). Each record needs a reference string (default field
``reference``, i.e. the WAD ``alter`` reminder) and a prediction string (default
field ``prediction``). Records missing either one are skipped, not scored as 0.

Output
------
A JSON object on stdout (and in ``--out`` when given)::

    {"rouge1": 0.41, "rouge2": 0.17, "rougeL": 0.36,
     "scored": 1007, "skipped": {"missing_reference": 0, "missing_prediction": 0}}

Requires
--------
    pip install rouge-score
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ("rouge1", "rouge2", "rougeL")
DEFAULT_REF_FIELD = "reference"
DEFAULT_PRED_FIELD = "prediction"


def read_records(path):
    """Yield ``(1-based number, record)`` for a JSON array or JSON Lines file."""
    with Path(path).open(encoding="utf-8") as stream:
        first = ""
        for line in stream:
            if line.strip():
                first = line
                break
        else:
            raise ValueError("empty prediction file")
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


def make_scorer(use_stemmer=True):
    """The original scorer: three ROUGE variants, Porter stemming enabled."""
    from rouge_score import rouge_scorer

    return rouge_scorer.RougeScorer(list(METRICS), use_stemmer=use_stemmer)


def rouge_f1(scorer, reference, prediction):
    """F1 of every ROUGE variant for one (reference, prediction) pair."""
    scores = scorer.score(reference, prediction)
    return {name: scores[name].fmeasure for name in METRICS}


def evaluate(paths, ref_field=DEFAULT_REF_FIELD, pred_field=DEFAULT_PRED_FIELD, use_stemmer=True):
    """Mean ROUGE F1 over all scorable records of ``paths``."""
    scorer = make_scorer(use_stemmer)
    totals = {name: 0.0 for name in METRICS}
    skipped = {"missing_reference": 0, "missing_prediction": 0}
    scored = 0
    for path in paths:
        for number, record in read_records(path):
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            reference = record.get(ref_field)
            prediction = record.get(pred_field)
            if not isinstance(reference, str) or not reference.strip():
                skipped["missing_reference"] += 1
                continue
            if not isinstance(prediction, str) or not prediction.strip():
                skipped["missing_prediction"] += 1
                continue
            for name, value in rouge_f1(scorer, reference, prediction).items():
                totals[name] += value
            scored += 1
    if not scored:
        raise ValueError(
            f"no scorable records (fields {ref_field!r}/{pred_field!r}; skipped {skipped})"
        )
    report = {name: totals[name] / scored for name in METRICS}
    report["scored"] = scored
    report["skipped"] = skipped
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Mean ROUGE-1/2/L F1 for WalkVLM-LR predictions.",
        epilog=__doc__.split("Usage", 1)[-1].split("Input", 1)[0].strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("preds", nargs="+", type=Path,
                        help="JSON Lines prediction files from eval/run_inference.py")
    parser.add_argument("--ref_field", default=DEFAULT_REF_FIELD,
                        help=f"reference text field (default: {DEFAULT_REF_FIELD})")
    parser.add_argument("--pred_field", default=DEFAULT_PRED_FIELD,
                        help=f"generated text field (default: {DEFAULT_PRED_FIELD})")
    parser.add_argument("--no_stemmer", dest="use_stemmer", action="store_false",
                        help="disable Porter stemming (the original uses it)")
    parser.add_argument("--out", type=Path, help="also write the JSON report to this path")
    args = parser.parse_args(argv)

    try:
        report = evaluate(args.preds, args.ref_field, args.pred_field, args.use_stemmer)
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
