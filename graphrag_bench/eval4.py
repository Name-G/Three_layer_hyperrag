"""GraphRAG-Bench 四项指标：Context Relevance、Evidence Recall、ROUGE-L、Answer Correctness。

- CR / ER：直接复用 bench_eval_local.py 里逐字照抄官方的实现；
- ROUGE-L：调用官方 Evaluation/metrics/rouge.py；
- Answer Correctness：调用官方 prompt 与公式
  （0.75×事实性 F1 + 0.25×语义相似度，金标语句按题缓存，跨框架复用）。

用法：
    python scripts/bench_eval4.py --data outputs/bench_dense_sub200.gen.json \
        --out outputs/bench_eval4_dense_sub200.txt --metrics cr,er,rouge,ac --workers 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from config import OUTPUT_ROOT, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, resolve  # noqa: E402

from graphrag_bench.eval_local import (Judge, context_relevance, evidence_recall,  # noqa: E402
                                       parse_json_loose)
from Evaluation.metrics.answer_accuracy import (  # noqa: E402
    STATEMENT_GENERATOR_PROMPT, CORRECTNESS_PROMPT_TEMPLATE, CORRECTNESS_EXAMPLES,
    fbeta_score)
from Evaluation.metrics.coverage import compute_coverage_score  # noqa: E402
from Evaluation.metrics.faithfulness import compute_faithfulness_score  # noqa: E402


def _patch_faithfulness_statements() -> None:
    """官方 `_generate_statements` 只接受 JSON **列表**；本地模型常返回
    {"statements": [...]}，会被判成空列表，导致 FS 恒为 nan。这里只放宽解析。"""
    import Evaluation.metrics.faithfulness as _faith
    from Evaluation.metrics.faithfulness import STATEMENT_GENERATOR_PROMPT as _P

    async def _gen(question, answer, llm, callbacks, max_retries, self_healing=False):
        prompt = _P.format(question=question[:500], answer=answer[:3000])
        for mt in (2048, 4096, 8192):
            raw = await llm.ainvoke(prompt, config={}, max_tokens=mt)
            obj = parse_json_loose(raw.content)
            if not isinstance(obj, (list, dict)):
                obj = _last_json_array(raw.content)
            if isinstance(obj, list):
                return [str(x).strip() for x in obj if str(x).strip()]
            if isinstance(obj, dict):
                for k in ("statements", "answers", "items", "list", "output", "result"):
                    if isinstance(obj.get(k), list):
                        return [str(x).strip() for x in obj[k] if str(x).strip()]
        return []

    _faith._generate_statements = _gen


def _last_json_array(text: str):
    """取文本里**最后一个**完整 JSON 数组。

    本地 27B 判忠实度时会先写一大段口语化分析，最后才输出 JSON 数组；官方解析器
    `re.search(r"\\{[\\s\\S]*\\}")` 抓的是第一个 `{}`，于是在这段前言上失败 → 判定条目 0
    → FS 记 nan。这里按括号配对找出所有候选数组，从后往前取第一个能解析的。
    """
    cands, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "[":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "]":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    cands.append(text[start:i + 1])
                    start = None
    for c in reversed(cands):
        try:
            o = json.loads(c)
        except Exception:
            o = parse_json_loose(c)
        if isinstance(o, list) and o:
            return o
    return None


def _json_items(text: str):
    """从判分输出里抠出条目列表。

    本地 27B 的三种常见形态都要能吃下：
      1) 纯 JSON 数组（最好）；
      2) 先一段口语分析，最后才给数组（取最后一个数组）；
      3) **一行一个 JSON 对象、不包数组**（NDJSON，这里最常见，也是最坑的一种：
         官方正则抓第一个 `{}` 只能拿到第一条）。
    """
    arr = _last_json_array(text)
    if isinstance(arr, list) and any(isinstance(x, dict) for x in arr):
        return arr
    items, depth, start, in_str, esc = [], 0, None, False, False
    for i, ch in enumerate(text):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth:
                depth -= 1
                if depth == 0 and start is not None:
                    try:
                        o = json.loads(text[start:i + 1])
                    except Exception:
                        o = None
                    if isinstance(o, dict) and ("verdict" in o or "attributed" in o):
                        items.append(o)
                    start = None
    return items


def _stmt_batches(stmts: list[str], limit: int = 4800) -> list[list[str]]:
    """官方把陈述列表硬切到 [:5000] 字符，长列表会被切在数组中间 → prompt 本身是坏 JSON，
    模型于是返回垃圾。这里按字符预算切成若干批，逐批判定再合并（口径不变：仍算"被支持
    的陈述占比"，只是不再丢弃尾部）。"""
    out, cur = [], []
    for s in stmts:
        cand = cur + [s]
        if cur and len(json.dumps(cand, ensure_ascii=False)) > limit:
            out.append(cur)
            cur = [s]
        else:
            cur = cand
    if cur:
        out.append(cur)
    return out or [[]]


def _patch_faithfulness_verdicts() -> None:
    """官方 `_evaluate_statements` 的失败模式：输出被 2k 上限截断，或前言干扰解析。
    这里保持同一 prompt、同一字段校验，只做三件事：按预算分批、放大输出上限、从后往前取数组。"""
    import Evaluation.metrics.faithfulness as _faith
    from Evaluation.metrics.faithfulness import (FAITHFULNESS_EVALUATION_PROMPT as _P,
                                                FAITHFULNESS_EXAMPLES as _EX,
                                                _validate_verdicts as _val)

    async def _one(batch, context, llm, examples):
        prompt = _P.format(examples=examples, context=context[:10000],
                           statements=json.dumps(batch, ensure_ascii=False))
        for mt in (4096, 8192, 16384):
            raw = await llm.ainvoke(prompt, config={}, max_tokens=mt)
            v = _val(_json_items(raw.content))
            if v:
                return v
        return []

    async def _eval(statements, context, llm, callbacks, max_retries, self_healing=False):
        examples = "\n".join(
            f"Input: {json.dumps(e['input'])}\nOutput: {json.dumps(e['output'])}" for e in _EX)
        verdicts: list[dict] = []
        for batch in _stmt_batches(statements):
            verdicts.extend(await _one(batch, context, llm, examples))
        return verdicts

    _faith._evaluate_statements = _eval


_patch_faithfulness_statements()
_patch_faithfulness_verdicts()


class _LangChainLLM:
    """把本地 Judge 适配成官方指标要求的 langchain 接口（只需要 ainvoke）。"""

    def __init__(self, judge):
        self.judge = judge

    async def ainvoke(self, prompt, config=None, max_tokens=None, **kw):
        from langchain_core.messages import AIMessage
        text = await asyncio.to_thread(self.judge.ask, prompt, max_tokens)
        return AIMessage(content=text)
from Evaluation.metrics.rouge import compute_rouge_score  # noqa: E402


def gen_statements(judge: Judge, question: str, text: str,
                   max_tokens: int = 4096) -> list[str]:
    if not text.strip():
        return []
    prompt = STATEMENT_GENERATOR_PROMPT.format(question=question, answer=text)
    for mt in (max_tokens, max_tokens * 2, max_tokens * 4):
        obj = parse_json_loose(judge.ask(prompt, max_tokens=mt))
        if isinstance(obj, list):
            return [str(x) for x in obj]
        if isinstance(obj, dict):
            for key in ("statements", "answers", "items", "list", "output", "result"):
                if isinstance(obj.get(key), list):
                    return [str(x) for x in obj[key]]
            return [str(v) for v in obj.values()]
    return []


# 事实性判断要逐条写出「陈述 + 理由」，长答案（创作题 1.5k 字 / 30+ 陈述）很容易顶到
# 2k token 上限被截断：JSON 不闭合 → 解析失败 → 旧代码静默返回 0.0，等于把「评测调用
# 被截断」记成了「答案全错」。这里按需放大上限，扩到顶仍失败则记 nan 并计数，不冒充 0。
_FAIL_LOCK = threading.Lock()


def factuality(judge: Judge, question: str, ans_stmts: list[str],
               gt_stmts: list[str], max_tokens: int = 8192,
               counter: dict | None = None) -> float:
    if not ans_stmts and not gt_stmts:
        return 1.0
    examples = "\n".join(
        f"Input: {json.dumps(ex['input'])}\nOutput: {json.dumps(ex['output'])}"
        for ex in CORRECTNESS_EXAMPLES)
    prompt = CORRECTNESS_PROMPT_TEMPLATE.format(
        examples=examples, question=question,
        answer=json.dumps(ans_stmts), ground_truth=json.dumps(gt_stmts))
    # 第三次以后是**重试同一档**：本地 27B 在 temperature=0 下仍偶发输出不可解析的变体，
    # 失败是随机的而不是结构性的（实测同一题手动再调一次就能解析成功），所以多给两次机会。
    for mt in (max_tokens, max_tokens * 2, max_tokens * 4, max_tokens, max_tokens * 2):
        obj = parse_json_loose(judge.ask(prompt, max_tokens=mt))
        if isinstance(obj, dict) and any(k in obj for k in ("TP", "FP", "FN")):
            tp = len(obj.get("TP") or [])
            fp = len(obj.get("FP") or [])
            fn = len(obj.get("FN") or [])
            return float(fbeta_score(tp, fp, fn, 1.0))
    if counter is not None:
        with _FAIL_LOCK:
            counter["fact_parse_fail"] = counter.get("fact_parse_fail", 0) + 1
    return float("nan")


def cosine01(a, b) -> float:
    import numpy as np
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float((float(a @ b) / (na * nb) + 1.0) / 2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--metrics", default="cr,er,rouge,ac")
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--api-key", default=LLM_API_KEY)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--ac-max-tokens", type=int, default=8192,
                    help="事实性判断的输出上限。创作题答案长、陈述多，2k 会截断 JSON；"
                         "解析失败会自动翻倍重试，此值只是起点")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids-file", default=None,
                    help="只评这些题号（用于把 509 题结果截到同一批 200 题）")
    ap.add_argument("--gt-cache", default=str(OUTPUT_ROOT / "ac_gt_statements.json"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--fresh", action="store_true", help="丢弃已有的逐题增量结果，从头评")
    args = ap.parse_args()
    want = {m.strip() for m in args.metrics.split(",") if m.strip()}

    items = json.loads(resolve(args.data).read_text(encoding="utf-8"))
    if args.ids_file:
        want = [x["id"] for x in json.loads(resolve(args.ids_file).read_text(encoding="utf-8"))]
        order = {qid: i for i, qid in enumerate(want)}
        items = sorted((it for it in items if it["id"] in order),
                       key=lambda it: order[it["id"]])
    if args.limit:
        items = items[:args.limit]
    print(f"题：{len(items)}  指标：{sorted(want)}", flush=True)

    judge = Judge(args.base_url, args.model, args.api_key, args.timeout, args.max_tokens)
    llm_lc = _LangChainLLM(judge)

    # 语义相似度向量一次性批量算好（线程里只做 LLM 调用）
    avec: dict[str, object] = {}
    gvec: dict[str, object] = {}
    if "ac" in want:
        from common.embedder import Embedder
        emb = Embedder(device=args.device, batch_size=32)
        texts = [it.get("generated_answer") or "" for it in items] + \
                [it.get("ground_truth") or "" for it in items]
        V = emb.encode(texts)
        for i, it in enumerate(items):
            avec[it["id"]] = V[i]
            gvec[it["id"]] = V[len(items) + i]

    gt_cache_path = resolve(args.gt_cache)
    gt_cache = (json.loads(gt_cache_path.read_text(encoding="utf-8"))
                if gt_cache_path.exists() else {})
    cache_lock = threading.Lock()
    stats: dict[str, int] = {"fact_parse_fail": 0}

    t0 = time.time()

    def run(it):
        qid, q = it["id"], it["question"]
        ctx = it.get("context") or ""
        ans = it.get("generated_answer") or ""
        gt = it.get("ground_truth") or ""
        row = dict(id=qid, qtype=it.get("question_type"),
                   ctx_chars=len(ctx), ans_chars=len(ans))
        cr = er = rouge = ac = cov = fs = float("nan")
        if "cr" in want:
            cr = context_relevance(judge, q, ctx)
        if "er" in want:
            er = evidence_recall(judge, q, ctx, it.get("evidence", ""))
        if "rouge" in want:
            rouge = asyncio.run(compute_rouge_score(ans, gt))
        if "ac" in want:
            with cache_lock:
                gs = gt_cache.get(qid)
            if gs is None:
                gs = gen_statements(judge, q, gt, args.ac_max_tokens)
                with cache_lock:
                    gt_cache[qid] = gs
            as_ = gen_statements(judge, q, ans, args.ac_max_tokens)
            fact = factuality(judge, q, as_, gs, args.ac_max_tokens, stats)
            sim = cosine01(avec[qid], gvec[qid])
            ac = 0.75 * fact + 0.25 * sim
        if "cov" in want:      # 难度 3/4：参考答案的事实被回答覆盖的比例
            cov = asyncio.run(compute_coverage_score(q, gt, ans, llm_lc))
        if "fs" in want:       # 难度 4：回答的陈述能被上下文支持的比例
            fs = asyncio.run(compute_faithfulness_score(q, ans, [ctx], llm_lc))
        row.update(cr=cr, er=er, rouge=rouge, ac=ac, cov=cov, fs=fs)
        return row

    # 逐题增量落盘：长跑被中断后，重跑同一命令会跳过已完成的题
    out_path = resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = out_path.with_suffix(".partial.jsonl")
    done: dict[str, dict] = {}
    if part_path.exists() and not args.fresh:
        for line in part_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done[r["id"]] = r
            except Exception:
                pass
        print(f"已有逐题结果 {len(done)} 条，跳过", flush=True)
    elif part_path.exists():
        part_path.unlink()

    write_lock = threading.Lock()

    def run_cached(it):
        if it["id"] in done:
            return done[it["id"]]
        r = run(it)
        with write_lock:
            with part_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return r

    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_cached, items), 1):
            rows.append(r)
            extra = "".join(f" {k.upper()}={r[k]:.3f}" for k in ("cov", "fs")
                            if k in want and r[k] == r[k])
            print(f"  [{i}/{len(items)}] {r['id']} CR={r['cr']:.2f} ER={r['er']:.2f} "
                  f"ROUGE-L={r['rouge']:.3f} AC={r['ac']:.3f}{extra} {time.time()-t0:.0f}s",
                  flush=True)

    gt_cache_path.parent.mkdir(parents=True, exist_ok=True)
    gt_cache_path.write_text(json.dumps(gt_cache, ensure_ascii=False), encoding="utf-8")

    import numpy as np
    names = [m for m in ("cr", "er", "rouge", "ac", "cov", "fs") if m in want]
    lines = []
    def emit(*a):
        s = " ".join(str(x) for x in a); print(s); lines.append(s)
    emit("=" * 76)
    emit(f"GraphRAG-Bench 指标（本地 judge: {args.model}）  题数 {len(rows)}")
    emit("=" * 76)
    emit(f"{'题型':<22}{'题数':>5}" + "".join(f"{n.upper():>12}" for n in names))
    by_type: dict[str, list] = {}
    for r in rows:
        by_type.setdefault(r["qtype"] or "?", []).append(r)
    for t, rs in by_type.items():
        vals = []
        for n in names:
            xs = [r[n] for r in rs if r[n] == r[n]]
            vals.append(f"{(np.mean(xs) if xs else float('nan')):>12.4f}")
        emit(f"{t:<22}{len(rs):>5}" + "".join(vals))
    vals = []
    for n in names:
        xs = [r[n] for r in rows if r[n] == r[n]]
        vals.append(f"{(np.mean(xs) if xs else float('nan')):>12.4f}")
    emit(f"{'全部':<22}{len(rows):>5}" + "".join(vals))
    emit("")
    if "ac" in want:
        nf = stats["fact_parse_fail"]
        emit(f"事实性判断解析失败 {nf} 题（已记 nan，不计入均值）")
    emit(f"总调用 {judge.calls} 次，耗时 {time.time()-t0:.0f}s")
    emit("=" * 76)

    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(rows, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print(f"已写 {out}")


if __name__ == "__main__":
    main()
