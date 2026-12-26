"""给“单段上下文”类交付加住院时间线（块头无法逐块加日期时的等价处理）。

用于 LightRAG / HyperRAG 原生 / GraphRAG 原生：这些交付只有一个 __ctx__ 文本，
没有逐块的 note 标签，所以在最前面加一行
    Record timeline: note_1 <date>; note_2 <date>; note_3 <date>
日期从该题自己的章节块文本里的 Chartdate 解析。

用法：
    PYTHONHASHSEED=0 python experiments/hyperretriever_transfer/47_timeline_prepend.py \
        --delivery outputs/ehrnoteqa/ret105_lightrag.json \
        --out outputs/ehrnoteqa/ret105_soft_dates_lightrag.json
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
D = re.compile(r"\b(21\d{2}-\d{2}-\d{2})\b")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delivery", required=True)
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    qs = {q["id"]: q for q in json.loads(resolve(args.subset).read_text(encoding="utf-8"))}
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
