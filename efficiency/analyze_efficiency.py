"""Merge retrieval timing, answers/judges, and produce efficiency figures.

Outputs:
  - per_question.csv / per_question.json
  - summary.csv / summary.md
  - scatter regression figures (PNG/PDF): answer length, retrieval time, correctness score
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT, resolve  # noqa: E402
from common.run_spec import add_dataset_args, dataset_dir, output_file, dataset_slug  # noqa: E402


def mean(xs):
    return float(np.mean(xs)) if xs else float("nan")


def pearson(x, y):
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan"), float("nan")
    r = float(np.corrcoef(x, y)[0, 1])
    # two-sided p via t distribution if scipy available, else normal approx
    try:
        from scipy import stats
        p = float(stats.pearsonr(x, y)[1])
    except Exception:
        n = len(x)
        t = r * math.sqrt((n - 2) / max(1e-12, 1 - r * r))
        from scipy.stats import t as tdist
        p = float(2 * (1 - tdist.cdf(abs(t), n - 2)))
    return r, p


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timing", default="", help="Timing JSON; default uses dataset identity")
    ap.add_argument("--contexts", default="", help="Contexts JSON; default uses dataset identity")
    ap.add_argument("--answers", required=True, help="Answers JSON for dense/graph_layered/hyper_layered")
    ap.add_argument("--scorer-answers", default="", help="Answers JSON for hyper_layered_dde; default uses dataset identity")
    ap.add_argument("--methods", default="dense,graph_layered,hyper_layered,hyper_layered_dde")
    ap.add_argument("--labels", default="")
    ap.add_argument("--out-dir", default="", help="Output directory; default uses dataset identity")
    add_dataset_args(ap)
    args = ap.parse_args()

    three_root = OUTPUT_ROOT / "three_layer"
    timing_path = resolve(args.timing) if args.timing else output_file(three_root, args, "timing")
    contexts_path = resolve(args.contexts) if args.contexts else output_file(three_root, args, "contexts")
    scorer_answers_path = resolve(args.scorer_answers) if args.scorer_answers else output_file(
        three_root, args, "answers", "qwen3.8_27b_dde")
    out_dir = resolve(args.out_dir) if args.out_dir else dataset_dir(three_root, args) / "efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = dataset_slug(args)
    timing = json.loads(timing_path.read_text(encoding="utf-8"))["methods"]
    new_answers = json.loads(resolve(args.answers).read_text(encoding="utf-8"))
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    labels = {}
    if args.labels:
        for part in args.labels.split(","):
            if "=" in part:
                k, v = part.split("=", 1); labels[k.strip()] = v.strip()
    default_labels = {
        "dense": "Dense",
        "graph_layered": "Graph layered",
        "hyper_layered": "Hypergraph layered",
        "hyper_layered_dde": "Hyper layered + DDE",
    }

    qids = sorted(new_answers.keys())
    import tiktoken
    tok = tiktoken.get_encoding("cl100k_base")

    scorer_cache = {}
    def get_answer(method, qid):
        if method in new_answers.get(qid, {}):
            return new_answers[qid][method]
        if method == "hyper_layered_dde":
            if not scorer_cache:
                scorer_cache["dde"] = json.loads(scorer_answers_path.read_text(encoding="utf-8"))
            return scorer_cache["dde"].get(qid, {}).get("hyper_layered")
        raise KeyError(f"no answers for {method} {qid}")

    rows = []
    for qid in qids:
        for m in methods:
            rec = get_answer(m, qid)
            if not rec or not rec.get("answer"):
                continue
            judge = rec.get("judge") or {}
            ans = rec.get("answer") or ""
            verdict = judge.get("verdict") or "unknown"
            pc = judge.get("point_coverage")
            if pc is None:
                pc = float("nan")
            rows.append({
                "method": m,
                "label": labels.get(m, default_labels.get(m, m)),
                "qid": qid,
                "retrieval_seconds": timing[m]["per_question"][qid]["median"],
                "answer_tokens": len(tok.encode(ans)),
                "point_coverage": float(pc),
                "verdict": verdict,
                "correct": int(verdict == "correct"),
                "ctx_chars": int(rec.get("context_chars") or timing[m]["per_question"][qid].get("ctx_chars") or 0),
            })

    # write per-question
    with (out_dir / f"per_question_{slug}.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    (out_dir / f"per_question_{slug}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    # summary
    summary = []
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        if not rs:
            continue
        vc = Counter(r["verdict"] for r in rs)
        lat = [r["retrieval_seconds"] for r in rs]
        ans = [r["answer_tokens"] for r in rs]
        cov = [r["point_coverage"] for r in rs]
        summary.append({
            "method": m,
            "label": labels.get(m, default_labels.get(m, m)),
            "n": len(rs),
            "accuracy": round(sum(r["correct"] for r in rs) / len(rs), 4),
            "correct": vc.get("correct", 0),
            "partial": vc.get("partial", 0),
            "wrong": vc.get("wrong", 0),
            "mean_point_coverage": round(mean(cov), 4),
            "mean_retrieval_s": round(mean(lat), 4),
            "median_retrieval_s": round(statistics.median(lat), 4),
            "p95_retrieval_s": round(float(np.percentile(lat, 95)), 4),
            "mean_answer_tokens": round(mean(ans), 1),
            "median_answer_tokens": round(statistics.median(ans), 1),
            "mean_ctx_chars": round(mean([r["ctx_chars"] for r in rs]), 0),
        })
    with (out_dir / f"summary_{slug}.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    (out_dir / f"summary_{slug}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# Efficiency summary ({slug})", "",
             "Retrieval time excludes index loading, keyword LLM extraction and answer generation; "
             "answer length uses tiktoken cl100k_base.", "",
             "| method | n | ACC | correct/partial/wrong | mean point_cov | mean retrieval(s) | median retrieval(s) | mean answer tokens | mean ctx chars |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['label']} | {r['n']} | {r['accuracy']:.3f} | "
                     f"{r['correct']}/{r['partial']}/{r['wrong']} | {r['mean_point_coverage']:.3f} | "
                     f"{r['mean_retrieval_s']:.4f} | {r['median_retrieval_s']:.4f} | "
                     f"{r['mean_answer_tokens']:.0f} | {r['mean_ctx_chars']:.0f} |")
    (out_dir / f"summary_{slug}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # regression stats per method for 3 metric pairs
    reg = {}
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        if len(rs) < 2:
            continue
        x_len = np.array([r["answer_tokens"] for r in rs], float)
        x_time = np.array([r["retrieval_seconds"] for r in rs], float)
        y_score = np.array([r["point_coverage"] for r in rs], float)
        r1, p1 = pearson(x_len, y_score)
        r2, p2 = pearson(x_time, y_score)
        r3, p3 = pearson(x_time, x_len)
        reg[m] = {
            "answer_len_vs_score": {"r": r1, "p": p1},
            "retrieval_time_vs_score": {"r": r2, "p": p2},
            "retrieval_time_vs_answer_len": {"r": r3, "p": p3},
        }
    (out_dir / f"regressions_{slug}.json").write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")

    # plotting
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = ["#4C78A8", "#F58518", "#54A24B", "#B279A2", "#E45756"]
    colors = {m: palette[i % len(palette)] for i, m in enumerate(methods)}
    plt.rcParams.update({
        "font.family": ["DejaVu Sans"],
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#191919",
        "text.color": "#191919",
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })

    def make_plot(xkey, ykey, xlabel, ylabel, title, fname, xlog=False):
        fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=160)
        for m in methods:
            rs = [r for r in rows if r["method"] == m]
            if len(rs) < 2:
                continue
            x = np.array([r[xkey] for r in rs], float)
            y = np.array([r[ykey] for r in rs], float)
            lab = labels.get(m, default_labels.get(m, m))
            ax.scatter(x, y, s=34, alpha=0.55, color=colors[m], edgecolors="white",
                       linewidths=0.4, label=lab)
            # regression line
            if np.std(x) > 0:
                b, a = np.polyfit(x, y, 1)
                xx = np.linspace(x.min(), x.max(), 100)
                ax.plot(xx, a + b * xx, "--", color=colors[m], linewidth=1.5, alpha=0.9)
        if xlog:
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle=":", color="#dddddd", linewidth=0.7)
        # regression stats box
        stat_lines = []
        for m in methods:
            if m not in reg:
                continue
            if xkey == "answer_tokens" and ykey == "point_coverage":
                st = reg[m]["answer_len_vs_score"]
            elif xkey == "retrieval_seconds" and ykey == "point_coverage":
                st = reg[m]["retrieval_time_vs_score"]
            else:
                st = reg[m]["retrieval_time_vs_answer_len"]
            lab = labels.get(m, default_labels.get(m, m))
            stat_lines.append(f"{lab}: r={st['r']:.3f}, p={st['p']:.3f}")
        ax.text(0.02, 0.98, "\n".join(stat_lines), transform=ax.transAxes,
                va="top", ha="left", fontsize=7.5,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=colors.get(methods[0], "#888888"), alpha=0.9))
        ax.legend(loc="lower right", fontsize=8, frameon=True, framealpha=0.9)
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(out_dir / f"{fname}_{slug}.{ext}")
        plt.close(fig)

    make_plot("answer_tokens", "point_coverage", "Answer Length (Tokens)",
              "Correctness Score (point coverage)", "Answer Length vs. Correctness Score",
              "fig_answer_len_vs_correctness")
    make_plot("retrieval_seconds", "point_coverage", "Retrieval Time (s)",
              "Correctness Score (point coverage)", "Retrieval Time vs. Correctness Score",
              "fig_retrieval_time_vs_correctness")
    make_plot("retrieval_seconds", "answer_tokens", "Retrieval Time (s)",
              "Answer Length (Tokens)", "Retrieval Time vs. Answer Length",
              "fig_retrieval_time_vs_answer_len")
    print(f"written figures -> {out_dir}")


if __name__ == "__main__":
    main()
