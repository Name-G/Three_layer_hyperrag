"""Generate answers and judge key-point coverage for three-layer contexts.

For each question and retrieval mode, the script answers from the delivered
context and optionally evaluates the answer with a selected judge model.
Dataset identity is supplied on the command line and included in output names.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from openai import AsyncOpenAI  # noqa: E402
from config import OUTPUT_ROOT, LLM_BASE_URL, LLM_MODEL, resolve  # noqa: E402
from common.run_spec import add_dataset_args, dataset_dir, output_file, validate_dataset_size  # noqa: E402
from three_layer import core as v2  # noqa: E402
from three_layer import budget as bmod  # noqa: E402
from three_layer import retrieve as nq  # noqa: E402

SETTING = "layer_14000_p4_g6_u4"
CFG = bmod.SETTINGS[SETTING]
MODES = ["hyper_layered", "hyper_flat", "graph_layered", "graph_flat"]


def make_contexts(raw):
    ctxs = {}
    for qid, qdata in raw.items():
        ctxs[qid] = {}
        for mode in MODES:
            if mode not in qdata:
                continue
            ctx, _ = bmod.format_budget(
                qdata[mode]["structured"],
                total_budget=CFG["total_budget"],
                layer_budgets=CFG["layer_budgets"],
                layer_notes=qdata[mode].get("layer_notes"),
            )
            ctxs[qid][mode] = ctx
    return ctxs


async def call_model(client, model, prompt, max_tokens=1500, disable_thinking=True):
    last = None
    for attempt in range(2):
        try:
            kwargs = dict(model=model, messages=[{"role": "user", "content": prompt}],
                          max_tokens=max_tokens, temperature=0, timeout=600)
            if disable_thinking:
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            r = await client.chat.completions.create(**kwargs)
            return (r.choices[0].message.content or "").strip()
        except Exception as e:
            last = e
            await asyncio.sleep(3)
    return f"[ERROR] {type(last).__name__}: {last}"


def parse_json(text):
    try:
        return v2.parse_keywords(text)
    except Exception:
        return None


async def judge_answer(client, model, q, answer, disable_thinking=True):
    points = q["gold_points"]
    prompt = f"""你是一名严格的医学问答评分员。请判断候选答案是否覆盖每个要点（同义表达即可）。
问题：{q['question']}
标准答案：{q['gold_answer']}
要点列表：
{json.dumps(points, ensure_ascii=False, indent=1)}
候选答案：
{answer}

只输出 JSON：
{{"covered": [true/false, ...], "verdict": "correct" | "partial" | "wrong"}}
covered 长度必须为 {len(points)}。"""
    txt = await call_model(client, model, prompt, max_tokens=800, disable_thinking=disable_thinking)
    obj = parse_json(txt)
    if not isinstance(obj, dict):
        obj = {"covered": [], "verdict": "parse_error", "raw": txt[:500]}
    cov = obj.get("covered") if isinstance(obj, dict) else None
    if not isinstance(cov, list):
        cov = [False] * len(points)
    cov = [bool(x) for x in (cov + [False] * len(points))[: len(points)]]
    return {"covered": cov, "point_coverage": sum(cov) / max(len(points), 1),
            "verdict": obj.get("verdict") if isinstance(obj, dict) else "parse_error"}


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--tag", default="qwen3.8_27b")
    ap.add_argument("--raw", default=str(OUTPUT_ROOT / "three_layer" / "raw_results.json"))
    ap.add_argument("--contexts", default="", help="precomputed qid -> {mode: context} JSON")
    ap.add_argument("--questions", default="", help="Question JSON file override")
    ap.add_argument("--out-dir", default="", help="Output root; dataset identity subdirectory is created")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stage", choices=["answer", "judge", "both"], default="both")
    ap.add_argument("--judge-base-url", default="")
    ap.add_argument("--judge-model", default=LLM_MODEL)
    ap.add_argument("--no-disable-thinking", action="store_true")
    add_dataset_args(ap)
    args = ap.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out_root = resolve(args.out_dir) if args.out_dir else OUTPUT_ROOT / "three_layer"
    out_dir = dataset_dir(out_root, args); out_dir.mkdir(parents=True, exist_ok=True)
    if args.contexts:
        ctxs_raw = json.loads(Path(args.contexts).read_text(encoding="utf-8"))
        validate_dataset_size(args, len(ctxs_raw), "questions in contexts")
        ctxs = {qid: {m: ctxs_raw[qid][m] for m in modes if m in ctxs_raw.get(qid, {})}
                for qid in ctxs_raw}
        raw = None
    else:
        raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
        validate_dataset_size(args, len(raw), "questions in raw results")
        ctxs = make_contexts(raw)
    question_list = nq.load_new_questions(args.questions or None)
    validate_dataset_size(args, len(question_list), "questions")
    questions = {q["id"]: q for q in question_list}
    ans_path = output_file(out_root, args, "answers", args.tag)
    answers = json.loads(ans_path.read_text(encoding="utf-8")) if ans_path.exists() else {}

    act_client = AsyncOpenAI(api_key="no-need", base_url=args.base_url, timeout=600)
    judge_base = args.judge_base_url or args.base_url
    judge_client = AsyncOpenAI(api_key="no-need", base_url=judge_base, timeout=600)
    disable_thinking = not args.no_disable_thinking

    sem = asyncio.Semaphore(args.workers)
    todo_answer = [(q, m) for q in questions for m in modes
                   if m in ctxs.get(q, {})
                   and not answers.get(q, {}).get(m, {}).get("answer")]
    print(f"answer todo={len(todo_answer)} model={args.model} modes={modes}", flush=True)

    if args.stage in ("answer", "both"):
        async def do_answer(qid, mode):
            q = questions[qid]
            ctx = ctxs[qid][mode]
            prompt = (
                "你是一名 CKM 临床助手。请只根据下面提供的检索证据回答问题，不要使用证据之外的知识；"
                "如果证据不足请明确说明。请分点回答，保留关键数值、实体名和指南依据。\n\n"
                f"【检索证据】\n{ctx}\n\n【问题】\n{q['question']}"
            )
            t0 = time.time()
            async with sem:
                ans = await call_model(act_client, args.model, prompt, max_tokens=1500,
                                       disable_thinking=disable_thinking)
            answers.setdefault(qid, {})[mode] = {"context_chars": len(ctx), "answer": ans,
                                                  "elapsed": round(time.time() - t0, 1)}
            ans_path.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[answer:{args.tag}] {qid} {mode} len={len(ans)} {time.time()-t0:.1f}s", flush=True)

        if args.workers <= 1:
            for qid, mode in todo_answer:
                await do_answer(qid, mode)
        else:
            await asyncio.gather(*[do_answer(qid, mode) for qid, mode in todo_answer])
        print("answer done", flush=True)

    if args.stage in ("judge", "both"):
        todo_judge = [(q, m) for q in questions for m in modes
                      if answers.get(q, {}).get(m, {}).get("answer")
                      and not answers.get(q, {}).get(m, {}).get("judge")]
        print(f"judge todo={len(todo_judge)} model={args.judge_model} url={judge_base}", flush=True)

        async def do_judge(qid, mode):
            q = questions[qid]
            ans = answers[qid][mode]["answer"]
            async with sem:
                jd = await judge_answer(judge_client, args.judge_model, q, ans,
                                        disable_thinking=disable_thinking)
            answers[qid][mode]["judge"] = jd
            ans_path.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"[judge:{args.tag}] {qid} {mode}: {jd['verdict']} {jd['point_coverage']:.2f}", flush=True)

        if args.workers <= 1:
            for qid, mode in todo_judge:
                await do_judge(qid, mode)
        else:
            await asyncio.gather(*[do_judge(qid, mode) for qid, mode in todo_judge])
        print("judge done", flush=True)

    # summary
    report = {}
    for mode in modes:
        rows = [answers[q][mode] for q in questions if q in answers and mode in answers[q]]
        judged = [r["judge"] for r in rows if r.get("judge")]
        if judged:
            report[mode] = {
                "n": len(judged),
                "ans_cov": round(sum(j["point_coverage"] for j in judged) / len(judged), 3),
                "verdicts": dict(Counter(j["verdict"] for j in judged)),
            }
    if report:
        output_file(out_root, args, "answer_summary", args.tag).write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
