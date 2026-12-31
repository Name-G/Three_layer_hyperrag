"""Compare retrieval-budget settings on three-layer deliveries.

Computes cue-based layer coverage for each configured budget setting and can
optionally generate answers and judge scores for selected settings.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path
from openai import AsyncOpenAI

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT, LLM_BASE_URL, LLM_MODEL, resolve  # noqa: E402
from common.run_spec import add_dataset_args, dataset_dir, output_file, validate_dataset_size  # noqa: E402
from three_layer import budget as bmod  # noqa: E402
from three_layer import retrieve as nq  # noqa: E402
from three_layer import answer_judge as am  # noqa: E402
from three_layer import coverage as covmod  # noqa: E402

SETTINGS = bmod.SETTINGS
MODES = nq.MODES
OUT_DIR = OUTPUT_ROOT / "three_layer" / "budget_compare"
RAW = OUTPUT_ROOT / "three_layer" / "raw_results.json"


def mean_report(per_question, mode):
    ss = [per_question[q][mode] for q in per_question]
    d = {}
    for k in ("patient", "guideline"):
        d[k] = round(sum(s["layer_coverage"][k]["coverage"] for s in ss) / len(ss), 3)
    uv = [s["layer_coverage"]["umls"]["coverage"] for s in ss
          if s["layer_coverage"]["umls"]["coverage"] is not None]
    d["umls"] = round(sum(uv) / len(uv), 3) if uv else None
    d["umls_n"] = len(uv)
    d["joint_mean"] = round(sum(s["layer_coverage"]["joint_mean"] for s in ss) / len(ss), 3)
    d["joint_full"] = sum(1 for s in ss if s["layer_coverage"]["joint_full"])
    d["context_chars"] = round(sum(s["context_chars"] for s in ss) / len(ss), 0)
    d["high_order_edges"] = round(sum(s["high_order_edges"] for s in ss) / len(ss), 1)
    return d


def coverage_table(report, questions):
    lines = ["| setting | mode | P | G | U(applicable) | joint_full | joint_mean | ctx_chars | high_order_edges |",
             "|---|---|---|---|---|---|---|---|---|"]
    for sname in SETTINGS:
        for mode in MODES:
            r = report[sname][mode]
            u = "NA" if r["umls"] is None else f"{r['umls']:.3f}(n={r['umls_n']})"
            lines.append(f"| {sname} | {mode} | {r['patient']:.3f} | {r['guideline']:.3f} | {u} | "
                         f"{r['joint_full']}/{len(questions)} | {r['joint_mean']:.3f} | "
                         f"{int(r['context_chars'])} | {r['high_order_edges']} |")
    return lines


def paired_report(summary, questions):
    """Compare layered and flat modes per question under each budget setting."""
    out = {}
    pairs = [("hyper", "hyper_layered", "hyper_flat"), ("graph", "graph_layered", "graph_flat")]
    for sname in SETTINGS:
        ps = {}
        for tag, lm, fm in pairs:
            d = {}
            for k in ("patient", "guideline", "umls"):
                w = l = t = 0
                for q in questions:
                    qid = q["id"]
                    a = summary[sname][qid][lm]["layer_coverage"][k]["coverage"]
                    b = summary[sname][qid][fm]["layer_coverage"][k]["coverage"]
                    if a is None or b is None:
                        continue
                    if a > b: w += 1
                    elif a < b: l += 1
                    else: t += 1
                d[k] = {"L>F": w, "L<F": l, "tie": t}
            diffs = []
            for q in questions:
                qid = q["id"]
                a = summary[sname][qid][lm]["layer_coverage"]["joint_mean"]
                b = summary[sname][qid][fm]["layer_coverage"]["joint_mean"]
                diffs.append(a - b)
            d["joint_mean"] = {"L>F": sum(x > 1e-9 for x in diffs),
                               "L<F": sum(x < -1e-9 for x in diffs),
                               "tie": sum(abs(x) < 1e-9 for x in diffs)}
            ps[tag] = d
        out[sname] = ps
    return out


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--questions", default="", help="Question JSON file override")
    ap.add_argument("--out-dir", default="", help="Output root; dataset identity subdirectory is created")
    ap.add_argument("--answer-setting", default="", help="Comma-separated budget settings to answer and judge")
    ap.add_argument("--modes", default=",".join(MODES), help="回答/judge 的模式")
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--tag", default="qwen3.8_27b")
    ap.add_argument("--judge-base-url", default="")
    ap.add_argument("--judge-model", default=LLM_MODEL)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-disable-thinking", action="store_true")
    add_dataset_args(ap)
    args = ap.parse_args()

    out_root = resolve(args.out_dir) if args.out_dir else OUTPUT_ROOT / "three_layer"
    out_dir = dataset_dir(out_root, args); out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    validate_dataset_size(args, len(raw), "questions in raw results")
    questions = nq.load_new_questions(args.questions or None)
    validate_dataset_size(args, len(questions), "questions")
    qmap = {q["id"]: q for q in questions}

    # 1) 覆盖统计
    contexts = {}
    summary = {}
    for sname, cfg in SETTINGS.items():
        contexts[sname] = {}
        summary[sname] = {}
        for q in questions:
            qid = q["id"]
            contexts[sname][qid] = {}
            summary[sname][qid] = {}
            for mode in MODES:
                ctx, inc = bmod.format_budget(
                    raw[qid][mode]["structured"],
                    total_budget=cfg["total_budget"],
                    layer_budgets=cfg["layer_budgets"],
                    layer_notes=raw[qid][mode].get("layer_notes"),
                )
                cov = covmod.coverage(q, inc)
                contexts[sname][qid][mode] = {"context": ctx, "included": inc}
                summary[sname][qid][mode] = {
                    "layer_coverage": cov,
                    "context_chars": len(ctx),
                    "high_order_edges": sum(1 for e in inc.get("hyperedges", [])
                                            if len(e.get("entity_set") or []) >= 3),
                }

    report = {sname: {mode: mean_report(summary[sname], mode) for mode in MODES}
              for sname in SETTINGS}
    paired = paired_report(summary, questions)
    data = {
        "settings": SETTINGS,
        "modes": MODES,
        "coverage_note": "cue matching: exact alias OR numeric/English/Chinese 3-gram cue",
        "report": report,
        "paired": paired,
        "per_question": summary,
        "answer_report": {},
    }
    output_file(out_root, args, "summary_budget").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    lines = [f"# Budget comparison ({args.dataset_name}_{args.dataset_size})", "",
             "Coverage uses exact alias or digit/English-term/Chinese trigram cues on the delivered context.", ""]
    lines += coverage_table(report, questions)
    lines += ["", "配对（layered vs flat，同一问题/同一预算设置）：", "",
              "| setting | pair | P L>F/L<F/tie | G L>F/L<F/tie | U L>F/L<F/tie | joint_mean L>F/L<F/tie |",
              "|---|---|---|---|---|---|"]
    for sname in SETTINGS:
        for tag in ("hyper", "graph"):
            p = paired[sname][tag]
            lines.append(f"| {sname} | {tag} | {p['patient']['L>F']}/{p['patient']['L<F']}/{p['patient']['tie']} | "
                         f"{p['guideline']['L>F']}/{p['guideline']['L<F']}/{p['guideline']['tie']} | "
                         f"{p['umls']['L>F']}/{p['umls']['L<F']}/{p['umls']['tie']} | "
                         f"{p['joint_mean']['L>F']}/{p['joint_mean']['L<F']}/{p['joint_mean']['tie']} |")
    output_file(out_root, args, "summary_budget", ext=".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)

    # 2) 可选回答 + judge
    if args.answer_setting:
        settings_to_run = [x.strip() for x in args.answer_setting.split(",") if x.strip()]
        for sname in settings_to_run:
            assert sname in SETTINGS, sname
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        act_client = AsyncOpenAI(api_key="no-need", base_url=args.base_url, timeout=600)
        judge_client = AsyncOpenAI(api_key="no-need", base_url=args.judge_base_url or args.base_url, timeout=600)
        disable_thinking = not args.no_disable_thinking

        for sname in settings_to_run:
            ans_path = output_file(out_root, args, "answers", f"{args.tag}_{sname}")
            answers = json.loads(ans_path.read_text(encoding="utf-8")) if ans_path.exists() else {}
            sem = asyncio.Semaphore(args.workers)
            todo = [(q, m) for q in questions for m in modes
                    if not answers.get(q["id"], {}).get(m, {}).get("answer")]
            print(f"[budget answer] {sname} todo={len(todo)} model={args.model} modes={modes}", flush=True)

            async def do_one(q, mode):
                qid = q["id"]
                ctx = contexts[sname][qid][mode]["context"]
                prompt = (
                    "你是一名 CKM 临床助手。请只根据下面提供的检索证据回答问题，不要使用证据之外的知识；"
                    "如果证据不足请明确说明。请分点回答，保留关键数值、实体名和指南依据。\n\n"
                    f"【检索证据】\n{ctx}\n\n【问题】\n{q['question']}"
                )
                t0 = time.time()
                async with sem:
                    ans = await am.call_model(act_client, args.model, prompt, max_tokens=1500,
                                              disable_thinking=disable_thinking)
                jd = None
                if args.judge_model:
                    async with sem:
                        jd = await am.judge_answer(judge_client, args.judge_model, q, ans,
                                                   disable_thinking=disable_thinking)
                answers.setdefault(qid, {})[mode] = {
                    "context_chars": len(ctx), "answer": ans,
                    "judge": jd, "elapsed": round(time.time() - t0, 1),
                }
                ans_path.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
                verdict = jd["verdict"] if jd else "NA"
                cov = f"{jd['point_coverage']:.2f}" if jd else "NA"
                print(f"[budget:{sname}] {qid} {mode}: {verdict} {cov} "
                      f"len={len(ans)} {time.time()-t0:.1f}s", flush=True)

            if args.workers <= 1:
                for q, m in todo:
                    await do_one(q, m)
            else:
                await asyncio.gather(*[do_one(q, m) for q, m in todo])
            print(f"[budget] {sname} done", flush=True)

            ans_summary = {}
            for q in questions:
                qid = q["id"]
                for m in modes:
                    r = answers.get(qid, {}).get(m, {})
                    if r.get("judge"):
                        ans_summary.setdefault(qid, {})[m] = {
                            "answer_coverage": r["judge"]["point_coverage"],
                            "verdict": r["judge"]["verdict"],
                        }
            rep = {}
            for m in modes:
                vals = [ans_summary[q][m] for q in ans_summary if m in ans_summary[q]]
                if not vals:
                    continue
                rep[m] = {
                    "n": len(vals),
                    "ans_cov": round(sum(v["answer_coverage"] for v in vals) / len(vals), 3),
                    "verdicts": dict(Counter(v["verdict"] for v in vals)),
                }
            data["answer_report"][sname] = rep
            data.setdefault("answer_eval", {})[sname] = {
                "tag": args.tag, "model": args.model, "judge_model": args.judge_model,
                "modes": modes, "summary": rep,
            }
            output_file(out_root, args, "summary_budget").write_text(
                json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            alines = [f"# Answer/judge summary: budget setting `{sname}`", "",
                      f"模型={args.model}，judge={args.judge_model}", "",
                      "| mode | n | ans_cov | verdicts |", "|---|---|---|---|"]
            for m in modes:
                if m in rep:
                    r = rep[m]
                    alines.append(f"| {m} | {r['n']} | {r['ans_cov']:.3f} | {r['verdicts']} |")
            diffs = []
            for pair_lm, pair_fm in (("hyper_layered", "hyper_flat"), ("graph_layered", "graph_flat")):
                if pair_lm in modes and pair_fm in modes:
                    ds = [ans_summary[q][pair_lm]["answer_coverage"] - ans_summary[q][pair_fm]["answer_coverage"]
                          for q in ans_summary if pair_lm in ans_summary[q] and pair_fm in ans_summary[q]]
                    alines.append(f"- {pair_lm} - {pair_fm}: L>F/L<F/tie = "
                                  f"{sum(x>1e-9 for x in ds)}/{sum(x<-1e-9 for x in ds)}/{sum(abs(x)<1e-9 for x in ds)}")
            output_file(out_root, args, "answer_summary_budget", f"{sname}_{args.tag}", ext=".md").write_text(
                "\n".join(alines) + "\n", encoding="utf-8")
            print("\n".join(alines), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
