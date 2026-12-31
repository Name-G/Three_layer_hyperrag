"""Split EHRNoteQA discharge summaries into sentence-based chunks.

Chunks are formed by accumulating sentences up to a character limit with
optional overlap of the last sentences.  The output JSON keeps question and
choice metadata together with chunk IDs and texts.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import DATA_ROOT, resolve  # noqa: E402
DEFAULT_SRC = DATA_ROOT / "ehrnoteqa" / "EHRNoteQA_processed.jsonl"
SENT = re.compile(r"(?<=[.。！？；!?;:])\s+|\n+")


def split_sent(t: str) -> list[str]:
    return [s.strip() for s in SENT.split(t) if len(s.strip()) >= 15]


def chunk_text(text: str, max_chars: int, overlap_sent: int = 1) -> list[str]:
    """Accumulate sentences up to max_chars and overlap the last sentences."""
    sents = split_sent(text)
    out, cur, cur_len = [], [], 0
    for s in sents:
        if cur and cur_len + len(s) + 1 > max_chars:
            out.append(" ".join(cur))
            cur = cur[-overlap_sent:] if overlap_sent else []
            cur_len = sum(len(x) + 1 for x in cur)
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        out.append(" ".join(cur))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--max-chars", type=int, default=800)
    ap.add_argument("--overlap-sent", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.src).read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]

    out = []
    for r in rows:
        chunks = {}
        for k in ("note_1", "note_2", "note_3"):
            t = (r.get(k) or "").strip()
            if not t:
                continue
            for j, c in enumerate(chunk_text(t, args.max_chars, args.overlap_sent)):
                chunks[f"{r['patient_id']}-{k[-1]}-{j}"] = dict(
                    text=c, note=k, qid=None)
        out.append(dict(
            id=f"EHR-{r['patient_id']}", patient_id=r["patient_id"],
            question=r["question"], choices={x: r[f"choice_{x}"] for x in "ABCDE"},
            answer=r["answer"], category=r["category"], num_notes=r["num_notes"],
            chunks=chunks,
        ))

    p = resolve(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")

    nc = [len(x["chunks"]) for x in out]
    cl = [len(c["text"]) for x in out for c in x["chunks"].values()]
    print(f"题数 {len(out)}；每题块数 中位 {st.median(nc)} 均值 {st.mean(nc):.1f} "
          f"最少 {min(nc)} 最多 {max(nc)}")
    print(f"块长 中位 {st.median(cl)} 均值 {st.mean(cl):.0f} 最短 {min(cl)} 最长 {max(cl)}")
    by_n = {}
    for x in out:
        by_n.setdefault(x["num_notes"], []).append(len(x["chunks"]))
    for n in sorted(by_n):
        print(f"  {n} 篇 note：{len(by_n[n])} 题，每题块数中位 {st.median(by_n[n])}")
    print(f"已写 {p}")


if __name__ == "__main__":
    main()
