"""Re-judge an existing answers file with a different judge model.

Original answers are preserved; the script writes a new answers JSON and
summary JSON.  The judge returns per-point coverage and a verdict per answer.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openai import AsyncOpenAI  # noqa: E402
from config import LLM_BASE_URL, LLM_MODEL, resolve  # noqa: E402
from common.run_spec import add_dataset_args, validate_dataset_size  # noqa: E402
from three_layer import retrieve as nq  # noqa: E402
from three_layer import answer_judge as am  # noqa: E402


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-answers", required=True)
    ap.add_argument("--out-answers", required=True)
    ap.add_argument("--out-summary", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--questions", default="", help="Question JSON file override")
    ap.add_argument("--modes", default=",".join(nq.MODES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-disable-thinking", action="store_true")
    add_dataset_args(ap)
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    src_path = resolve(args.in_answers)
    dst_path = resolve(args.out_answers)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    src = json.loads(src_path.read_text(encoding="utf-8"))
    dst = json.loads(dst_path.read_text(encoding="utf-8")) if dst_path.exists() else {}
    question_list = nq.load_new_questions(args.questions or None)
    validate_dataset_size(args, len(question_list), "questions")
    questions = {q["id"]: q for q in question_list}

    for qid in questions:
        for m in modes:
            if m not in src.get(qid, {}):
                continue
            old = src[qid][m]
            cur = dst.setdefault(qid, {}).get(m, {})
            if not cur.get("answer"):
                dst[qid][m] = {
                    "context_chars": old.get("context_chars", 0),
                    "answer": old.get("answer", ""),
                    "elapsed": old.get("elapsed"),
                }

    client = AsyncOpenAI(api_key="no-need", base_url=args.base_url, timeout=600)
    disable_thinking = not args.no_disable_thinking
    todo = [(qid, m) for qid in questions for m in modes
            if dst.get(qid, {}).get(m, {}).get("answer")
            and not dst.get(qid, {}).get(m, {}).get("judge")]
    print(f"rejudge todo={len(todo)} model={args.model} url={args.base_url}", flush=True)
    sem = asyncio.Semaphore(args.workers)

    async def do_judge(qid, mode):
        q = questions[qid]
        ans = dst[qid][mode]["answer"]
        t0 = time.time()
        async with sem:
            jd = await am.judge_answer(client, args.model, q, ans,
                                       disable_thinking=disable_thinking)
        dst[qid][mode]["judge"] = jd
        dst_path.write_text(json.dumps(dst, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[judge:{args.model}] {qid} {mode}: {jd['verdict']} "
              f"{jd['point_coverage']:.2f} {time.time()-t0:.1f}s", flush=True)

    if args.workers <= 1:
        for qid, m in todo:
            await do_judge(qid, m)
    else:
        await asyncio.gather(*[do_judge(qid, m) for qid, m in todo])

    report = {}
    for mode in modes:
        judged = [dst[qid][mode]["judge"] for qid in questions
                  if mode in dst.get(qid, {}) and dst[qid][mode].get("judge")]
        if judged:
            report[mode] = {
                "n": len(judged),
                "ans_cov": round(sum(j["point_coverage"] for j in judged) / len(judged), 3),
                "verdicts": dict(Counter(j["verdict"] for j in judged)),
            }
    sum_path = resolve(args.out_summary)
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
