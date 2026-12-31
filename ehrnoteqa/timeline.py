"""Prepend a record timeline to single-context deliveries.

Some deliveries contain one combined context block instead of per-chunk headers.
This script prepends a line listing the note dates parsed from that question's
chunk texts.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import EHR_CACHE, resolve  # noqa: E402
from common.run_spec import add_dataset_args, validate_dataset_size  # noqa: E402
D = re.compile(r"\b(21\d{2}-\d{2}-\d{2})\b")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delivery", required=True)
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset.json"))
    ap.add_argument("--out", required=True)
    add_dataset_args(ap)
    args = ap.parse_args()

    qlist = json.loads(resolve(args.subset).read_text(encoding="utf-8"))
    validate_dataset_size(args, len(qlist), "questions")
    qs = {q["id"]: q for q in qlist}
    recs = json.loads(resolve(args.delivery).read_text(encoding="utf-8"))
    out = []
    for r in recs:
        q = qs[r["id"]]
        by = {}
        for cid, c in q["chunks"].items():
            by.setdefault(c["note"], set()).update(D.findall(c["text"]))
        line = "Record timeline: " + "; ".join(
            f"{n} {min(v)}" for n, v in sorted(by.items()) if v) + ".\n"
        chunks = {}
        for k, v in r["chunks"].items():
            chunks[k] = v
        if chunks:
            first = next(iter(chunks))
            chunks[first] = {**chunks[first], "text": line + (chunks[first].get("text") or "")}
        out.append({**{k: v for k, v in r.items() if k != "chunks"}, "chunks": chunks})

    p = resolve(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {p}（{len(out)} 题）")


if __name__ == "__main__":
    main()
