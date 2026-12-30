#!/usr/bin/env python3
"""Merge sharded test_alter predictions into a single JSONL sorted by index."""
import glob
import json
import sys
from pathlib import Path

out_dir = Path(sys.argv[1])
split = sys.argv[2] if len(sys.argv) > 2 else "test_alter"
rows = []
for f in sorted(glob.glob(str(out_dir / f"{split}_preds.shard*.jsonl"))):
    rows.extend(json.loads(line) for line in open(f, encoding="utf-8") if line.strip())
rows.sort(key=lambda r: r["index"])
with (out_dir / f"{split}_preds.jsonl").open("w", encoding="utf-8") as out:
    for r in rows:
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
print(json.dumps({"merged": len(rows), "missing_frame": sum(r["missing_frame"] for r in rows),
                  "empty_prediction": sum(not r.get("prediction") for r in rows)}))
