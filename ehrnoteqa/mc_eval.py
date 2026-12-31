"""Evaluate multiple-choice deliveries with strict option prompts.

The script consumes a delivery JSON file whose records contain chunks, question,
choices and gold answer fields.  Prompt style ``strict`` allows the model to
answer UNKNOWN when the delivered context is insufficient.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import resolve  # noqa: E402
from common.run_spec import add_dataset_args, validate_dataset_size  # noqa: E402

PROMPT = """You are a clinician answering a multiple-choice question about a patient, using only the provided excerpts from the patient's discharge summaries.

---Patient Record---
{context}

---Question---
{question}

---Options---
A. {a}
B. {b}
C. {c}
D. {d}
E. {e}

Answer with the single best option letter (A, B, C, D or E). Output only the letter.
"""

STRICT_PROMPT = """You are a clinician answering a multiple-choice question about a patient.

---Patient Record---
{context}

---Question---
{question}

---Options---
A. {a}
B. {b}
C. {c}
D. {d}
E. {e}

Instructions:
- Use ONLY the facts written in the Patient Record above.
- Do NOT use outside knowledge, medical priors, or assumptions.
- If the Patient Record does not contain enough information to determine the answer, reply exactly: UNKNOWN
- Otherwise reply with the single best option letter (A, B, C, D or E).
Output only the letter or UNKNOWN.
"""

LETTER = re.compile(r"\b([A-E])\b")


def parse_letter(txt: str) -> str | None:
    m = LETTER.search((txt or "").upper())
    return m.group(1) if m else None


class LLM:
    def __init__(self, base_url, model, key, timeout, max_tokens):
        from openai import OpenAI
        self.cli = OpenAI(base_url=base_url, api_key=key, timeout=timeout, max_retries=2)
        self.model, self.max_tokens = model, max_tokens
        self.lock = threading.Lock()
        self.calls = 0

    def ask(self, prompt: str) -> str:
        last = None
        for attempt in range(4):
            try:
                r = self.cli.chat.completions.create(
                    model=self.model, messages=[{"role": "user", "content": prompt}],
                    temperature=0, max_tokens=self.max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False},
                                "repeat_penalty": 1.1})
                with self.lock:
                    self.calls += 1
                return (r.choices[0].message.content or "").strip()
            except Exception as e:
                last = e
                time.sleep(5 * (attempt + 1))
        raise last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--delivery", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--model", default="Qwen3.8-27B")
    ap.add_argument("--api-key", default="no-need")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--label", choices=["section", "note"], default="section",
                    help="块头怎么标：section=[Brief Hospital Course]；"
                         "note=[note_2 | Brief Hospital Course]")
    ap.add_argument("--ids", default="", help="只跑这些题号（逗号分隔）")
    ap.add_argument("--prompt-style", choices=["plain", "strict"], default="plain",
                    help="strict=only use retrieved context and allow UNKNOWN")
    add_dataset_args(ap)
    args = ap.parse_args()

    recs = json.loads(resolve(args.delivery).read_text(encoding="utf-8"))
    validate_dataset_size(args, len(recs), "delivery records")
    if args.ids:
        want = {x.strip() for x in args.ids.split(",") if x.strip()}
        recs = [r for r in recs if r["id"] in want]
    if args.limit:
        recs = recs[: args.limit]
    llm = LLM(args.base_url, args.model, args.api_key, args.timeout, args.max_tokens)

    def run(r):
        parts = []
        for cid, c in r["chunks"].items():
            if cid == "__rel__":
                parts.append(f"[Relations]\n{c['text']}")
                continue
            if cid == "__ent__":
                parts.append(f"[Entities]\n{c['text']}")
                continue
            if cid == "__edge__":
                parts.append(f"[Hyperedges]\n{c['text']}")
                continue
            sec = c.get("section") or ""
            if args.label == "note":
                head = f"{c.get('note') or ''} | {sec}" if sec else (c.get("note") or "")
            else:
                head = sec or c.get("note") or ""
            parts.append(f"[{head}]\n{c['text']}")
        ctx = "\n\n".join(parts)
        ch = r["choices"]
        tpl = STRICT_PROMPT if args.prompt_style == "strict" else PROMPT
        prompt = tpl.format(context=ctx, question=r["question"],
                            a=ch["A"], b=ch["B"], c=ch["C"], d=ch["D"], e=ch["E"])
        raw = llm.ask(prompt)
        pred = "UNKNOWN" if args.prompt_style == "strict" and "UNKNOWN" in (raw or "").upper() \
            else parse_letter(raw)
        return dict(id=r["id"], pred=pred, gold=r["answer"], raw=raw[:200],
                    ctx_chars=len(ctx), n_chunks=len(r["chunks"]),
                    chunk_ids=list(r["chunks"]), num_notes=r.get("num_notes"),
                    category=r.get("category"))

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for rec in ex.map(run, recs):
            rows.append(rec)
            print(f"  {rec['id']} pred={rec['pred']} gold={rec['gold']} "
                  f"chunks={rec['n_chunks']} ctx={rec['ctx_chars']}", flush=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    acc = sum(1 for r in rows if r["pred"] == r["gold"]) / max(len(rows), 1)
    print(f"\nn={len(rows)} acc {acc:.3f}  调用 {llm.calls} 次")
    print(f"已写 {out}")


if __name__ == "__main__":
    main()
