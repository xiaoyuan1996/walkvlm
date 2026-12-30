"""Preflight WAD/V4 reminder and keyword fields without loading images or models."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

# Use the maintained training parser, not a separate approximation of its rules.
_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))
from WalkStream.src.reminder_generation.src.open_r1.keyword_labels import MODES, resolve_keywords


def read_records(path):
    """Yield (1-based row/line number, record) for a JSON array or JSON Lines."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                break
        else:
            raise ValueError("empty annotation file")
        stream.seek(0)
        if line.lstrip().startswith("["):
            yield from enumerate(json.load(stream), start=1)
        else:
            for number, line in enumerate(stream, start=1):
                if line.strip():
                    try:
                        yield number, json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"line {number}: {exc.msg}") from exc


def check(path, mode):
    total = skipped = 0
    sources = Counter()
    for number, row in read_records(path):
        total += 1
        if not isinstance(row, dict) or not isinstance(row.get("frame_path"), str) or not row["frame_path"].strip():
            raise ValueError(f"row {number}: expected an object with a non-empty frame_path")
        if not any(isinstance(row.get(key), str) and row[key].strip() for key in ("reminder", "alter")):
            skipped += 1  # WAD includes frames with no reminder target.
            continue
        try:
            terms, source = resolve_keywords(row, mode)
        except ValueError as exc:
            raise ValueError(f"row {number} ({row['frame_path']}): {exc}") from exc
        if not terms:
            raise ValueError(f"row {number} ({row['frame_path']}): no usable keywords in {mode} mode")
        sources[source] += 1
    if not sources:
        raise ValueError(f"no reminder rows (read {total}; skipped {skipped} without reminder/alter)")
    return {"rows": total, "without_reminder": skipped, "reminder_rows": total - skipped,
            "keyword_source": mode, "by_source": dict(sources)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation", type=Path, help="JSON array or JSON Lines (including .json files)")
    parser.add_argument("--keyword_source", choices=MODES, default="annotated",
                        help="default: require explicit keyword annotations on every reminder row")
    args = parser.parse_args(argv)
    try:
        report = check(args.annotation, args.keyword_source)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{args.annotation}: {exc}\n")
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
