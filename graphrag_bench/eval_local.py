"""Local evaluation of retrieval-level metrics: Context Relevance and Evidence Recall.

Context Relevance asks the judge model twice and averages scores 0/1/2 divided
by two.  Evidence Recall asks whether each gold evidence sentence is supported
by the delivered context and averages the attributed indicator.  LLM calls use
the configured OpenAI-compatible endpoint.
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
from config import OUTPUT_ROOT, resolve  # noqa: E402
from common.run_spec import add_dataset_args, output_file, validate_dataset_size  # noqa: E402

CONTEXT_RELEVANCE_PROMPT = """### Instructions
You are a world class expert designed to evaluate the relevance score of a Context in order to answer the Question.
Your task is to determine if the Context contains proper information to answer the Question.
Do not rely on your previous knowledge about the Question.
Use only what is written in the Context and in the Question.

Scoring rules:
0. If the context does not contain any relevant information to answer the question, score 0.
1. If the context partially contains relevant information to answer the question, score 1.
2. If the context fully contains relevant information to answer the question, score 2.

Output format:
You must output strictly in JSON format with a single key "score".
No explanation, no additional text.

Example:
Question: What is the capital of France?
Context: Paris is the capital of France.
Output:
{{ "score": 2 }}

Now evaluate the following:
Question: {question}
Context: {context}
/no_think
"""

EVIDENCE_RECALL_PROMPT = """
### Task
You are given a list of evidences and a Context. For each evidence, determine whether it can be attributed to the Context.

Respond ONLY with a JSON object containing a "classifications" list. Each item should include:
- "statement": the exact evidence string
- "reason": a brief explanation (1 sentence)
- "attributed": 1 if the evidence can be attributed to the Context, otherwise 0

### Example
Input:
Context: "Einstein won the Nobel Prize in 1921 for physics."
Evidence: ["Einstein received the Nobel Prize", "He was born in Germany"]

Output:
{{
  "classifications": [
    {{
      "statement": "Einstein received the Nobel Prize",
      "reason": "Matches context about Nobel Prize",
      "attributed": 1
    }},
    {{
      "statement": "He was born in Germany",
      "reason": "Birth information not in context",
      "attributed": 0
    }}
  ]
}}

### Actual Input
Context: "{context}"

Evidence: {evidence}

Question: "{question}" (for reference only)

### Your Response:
"""


class Judge:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: int, max_tokens: int):
        from openai import OpenAI
        self.cli = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)
        self.model, self.max_tokens = model, max_tokens
        self.lock = threading.Lock()
        self.calls = 0

    def ask(self, prompt: str, max_tokens: int | None = None) -> str:
        kw = dict(model=self.model, messages=[{"role": "user", "content": prompt}],
                  temperature=0, max_tokens=max_tokens or self.max_tokens,
                  extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        last = None
        for attempt in range(4):
            try:
                r = self.cli.chat.completions.create(**kw)
                with self.lock:
                    self.calls += 1
                return (r.choices[0].message.content or "").strip()
            except Exception as e:          # 503 Loading model / 超时 / 连接抖动
                last = e
                time.sleep(5 * (attempt + 1))
        raise last


def parse_json_loose(s: str):
    """Try direct JSON parsing, then extract the first JSON object from text."""
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return None


def context_relevance(judge: Judge, question: str, context: str) -> float:
    if not question.strip() or not context.strip():
        return 0.0
    prompt = CONTEXT_RELEVANCE_PROMPT.format(question=question, context=context[:20000])
    scores = []
    for _ in range(2):
        for _try in range(2):
            raw = judge.ask(prompt)
            obj = parse_json_loose(raw)
            val = None
            if isinstance(obj, dict):
                val = obj.get("score", obj.get("rating"))
            if val is None:
                m = re.search(r"\b([012])\b", raw)
                val = int(m.group(1)) if m else None
            if val is not None and 0 <= float(val) <= 2:
                scores.append(float(val) / 2.0)
                break
    return sum(scores) / len(scores) if scores else float("nan")


def evidence_recall(judge: Judge, question: str, context: str, evidence) -> float:
    if not context.strip():
        return 0.0
    prompt = EVIDENCE_RECALL_PROMPT.format(question=question, context=context[:20000],
                                           evidence=evidence)
    for _try in range(2):
        raw = judge.ask(prompt)
        obj = parse_json_loose(raw)
        cl = obj.get("classifications") if isinstance(obj, dict) else None
        if isinstance(cl, list) and cl:
            vals = [int(c["attributed"]) for c in cl
                    if isinstance(c, dict) and c.get("attributed") in (0, 1, "0", "1")]
            if vals:
                return sum(vals) / len(vals)
    return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Results JSON to evaluate")
    ap.add_argument("--out", default="", help="Output JSON path (default includes dataset identity)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--model", default="Qwen3.8-27B")
    ap.add_argument("--api-key", default="no-need")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--metrics", choices=["both", "er", "cr"], default="both",
                    help="er=Evidence Recall only; cr=Context Relevance only")
    add_dataset_args(ap)
    args = ap.parse_args()

    items = json.loads(resolve(args.data).read_text(encoding="utf-8"))
    validate_dataset_size(args, len(items), "records in data file")
    out_path = resolve(args.out) if args.out else output_file(OUTPUT_ROOT / "graphrag_bench", args, "eval_local")
    if args.limit:
        items = items[:args.limit]
    judge = Judge(args.base_url, args.model, args.api_key, args.timeout, args.max_tokens)
    t0 = time.time()

    def run(it):
        ctx = it.get("context") or ""
        cr = context_relevance(judge, it["question"], ctx) if args.metrics in ("both", "cr") else float("nan")
        er = evidence_recall(judge, it["question"], ctx, it.get("evidence", "")) if args.metrics in ("both", "er") else float("nan")
        return dict(id=it["id"], qtype=it.get("question_type"), cr=cr, er=er,
                    ctx_chars=len(ctx))

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run, items), 1):
            rows.append(r)
            print(f"  [{i}/{len(items)}] {r['id']}  CR={r['cr']:.2f}  ER={r['er']:.2f}  "
                  f"{time.time()-t0:.0f}s", flush=True)

    by_type: dict[str, list] = {}
    for r in rows:
        by_type.setdefault(r["qtype"] or "?", []).append(r)

    lines = []
    def emit(*a):
        s = " ".join(str(x) for x in a); print(s); lines.append(s)

    emit("=" * 78)
    emit(f"GraphRAG-Bench 检索层指标（本地 judge: {args.model}）  题数 {len(rows)}")
    emit("=" * 78)
    emit(f"{'题型':<22}{'题数':>5}{'ContextRel':>12}{'EvidenceRecall':>16}{'NaN':>6}")
    for t, rs in by_type.items():
        cr = [r["cr"] for r in rs if r["cr"] == r["cr"]]
        er = [r["er"] for r in rs if r["er"] == r["er"]]
        nan = sum(1 for r in rs if r["cr"] != r["cr"] or r["er"] != r["er"])
        emit(f"{t:<22}{len(rs):>5}"
             f"{(sum(cr)/len(cr) if cr else float('nan')):>12.4f}"
             f"{(sum(er)/len(er) if er else float('nan')):>16.4f}{nan:>6}")
    emit("")
    emit(f"总调用 {judge.calls} 次，耗时 {time.time()-t0:.0f}s")
    emit("=" * 78)

    out = out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"已写 {out}")


if __name__ == "__main__":
    main()
