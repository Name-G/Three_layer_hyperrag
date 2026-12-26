"""EHR200 消融用辅助指标（确定性，无 LLM）。

对象：
  - full:       ret200_hyperrag_builder_mlp_budget.json     (超图 + MLP + 14k budget)
  - no_mlp:     ret200_hyperrag_builder_budget.json         (超图 + arity + 14k budget)
  - graph_mlp:  ret200_hyperrag_graph_query_mlp_budget.json (普通图 + MLP + 14k budget)

指标：C-ERec（金标实体覆盖）、上下文词召回、KMR、KP coverage、交付组成、
关系单元平均/最大 arity、每单元金标实体覆盖。
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import EHR_CACHE, OUTPUT_ROOT, resolve  # noqa: E402

STOP = {"the", "and", "for", "with", "from", "that", "this", "were", "was", "are",
        "have", "has", "had", "can", "may", "should", "would", "not", "but", "also",
        "its", "their", "which", "who", "what", "when", "where", "how", "why", "into",
        "about", "such", "some", "more", "most", "than", "then", "them", "these",
        "those", "there", "other", "only", "very", "often", "used", "using", "use",
        "is", "be", "been", "being", "it", "as", "on", "in", "of", "to", "at", "by",
        "or", "an", "a", "you", "your", "if", "will", "may", "might", "do", "does",
        "his", "her", "he", "she", "they", "we", "i", "patient", "patients"}


def nz(s: str) -> str:
    s = (s or "").lower().replace("-", " ")
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def stem(w: str) -> str:
    return w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w


def words(s: str) -> set:
    return {stem(w) for w in re.findall(r"[a-z]{3,}", nz(s)) if w not in STOP}


def ctx_text(rec: dict) -> str:
    return "\n".join(v.get("text", "") if isinstance(v, dict) else str(v)
                     for v in (rec.get("chunks") or {}).values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset_200.json"))
    ap.add_argument("--graphfile", default=str(EHR_CACHE / "graph_200p.json"))
    ap.add_argument("--full", default=str(OUTPUT_ROOT / "ehrnoteqa" / "ret200_hyperrag_path_khnn.json"))
    ap.add_argument("--full-dde", default="")
    ap.add_argument("--no-mlp", default=str(OUTPUT_ROOT / "ehrnoteqa" / "ret200_hyperrag_builder_arity_token.json"))
    ap.add_argument("--graph-mlp", default=str(OUTPUT_ROOT / "ehrnoteqa" / "ret200_hyperrag_graph_path_mlp_dde.json"))
    ap.add_argument("--out", default=str(OUTPUT_ROOT / "ehrnoteqa" / "ablation_metrics"))
    args = ap.parse_args()

    G = json.loads(resolve(args.graphfile).read_text(encoding="utf-8"))
    V = list(G["vertices"])
    pats = {v: re.compile(r"(?<![a-z0-9])" + re.escape(nz(v)) + r"s?(?![a-z0-9])")
            for v in V if len(nz(v)) >= 4}
    vlist = sorted(pats, key=len, reverse=True)

    def ents_in(text, cand):
        t = " " + nz(text) + " "
        out, used = set(), []
        for v in sorted(cand, key=len, reverse=True):
            m = pats[v].search(t)
            if not m:
                continue
            sp = m.span()
            if any(not (sp[1] <= a or sp[0] >= b) for a, b in used):
                continue
            out.add(v); used.append(sp)
        return out

    qs = {q["id"]: q for q in json.loads(resolve(args.subset).read_text(encoding="utf-8"))}
    sources = {
        "full": args.full,
        "full_dde": args.full_dde,
        "no_mlp": args.no_mlp,
        "graph_mlp": args.graph_mlp,
    }
    sources = {k: v for k, v in sources.items() if v}
    sysd = {}
    for name, path in sources.items():
        p = resolve(path)
        if p.exists():
            sysd[name] = {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))}
    names = sorted(sysd)
    ids = sorted(set(qs) & set.intersection(*[set(sysd[n]) for n in names]))

    EDGE_RE = re.compile(r"^\[patient (\d+)\] arity=(\d+) entities=(.*?) \| desc=", re.M)

    def one_system(name):
        per = {}
        for qid in ids:
            q = qs[qid]
            gold_text = q["choices"][q["answer"]]
            gold_e = ents_in(gold_text, vlist)
            gold_w = words(gold_text)
            txt = ctx_text(sysd[name][qid])
            ctx_e = ents_in(txt, gold_e)
            ctx_w = words(txt)
            # line-wise delivery composition
            lines = txt.splitlines()
            n_src = sum(1 for ln in lines if ln.startswith("[Source "))
            n_ent = sum(1 for ln in lines if ln.startswith("- [patient]"))
            edges = []
            for m in EDGE_RE.finditer(txt):
                edges.append((int(m.group(2)), m.group(3)))
            n_edge = len(edges)
            arities = [a for a, _ in edges]
            unit_ge = [len(ents_in(es, gold_e)) for _, es in edges]
            # source chars share: approximate via section positions
            src_chars = sum(len(m.group(0)) for m in re.finditer(r"(?ms)^\[Source .*?(?=^\[Source |^- \[patient\] |^\[patient \d+\] |\Z)", txt))
            per[qid] = dict(
                gold_e=len(gold_e), gold_w=len(gold_w),
                ctx_e=len(ctx_e & gold_e), ctx_w=len(ctx_w & gold_w),
                c_erec=len(ctx_e & gold_e) / max(1, len(gold_e)),
                c_wrec=len(ctx_w & gold_w) / max(1, len(gold_w)),
                kp_cov=1.0 if gold_e and gold_e <= ctx_e else 0.0,
                n_src=n_src, n_ent=n_ent, n_edge=n_edge,
                arity_mean=float(statistics.mean(arities)) if arities else 0.0,
                arity_max=float(max(arities)) if arities else 0.0,
                unit_ge_mean=float(statistics.mean(unit_ge)) if unit_ge else 0.0,
                unit_ge_max=float(max(unit_ge)) if unit_ge else 0.0,
                ctx_chars=len(txt),
                src_char_share=src_chars / max(1, len(txt)),
            )
        return per

    all_per = {name: one_system(name) for name in names}
    report = {}
    keys = ["c_erec", "c_wrec", "kp_cov", "n_src", "n_ent", "n_edge",
            "arity_mean", "arity_max", "unit_ge_mean", "unit_ge_max",
            "ctx_chars", "src_char_share"]
    for name in names:
        report[name] = {}
        for k in keys:
            vals = [all_per[name][q][k] for q in ids]
            report[name][k] = float(statistics.mean(vals)) if vals else 0.0
        report[name]["kmr_ent"] = 1.0 - report[name]["c_erec"]
        report[name]["kmr_word"] = 1.0 - report[name]["c_wrec"]

    out = {"n": len(ids), "systems": {k: str(v) for k, v in sources.items()}, "report": report}
    out_base = Path(args.out)
    if not out_base.is_absolute():
        out_base = ROOT / out_base
    out_base.parent.mkdir(parents=True, exist_ok=True)
    p = Path(str(out_base) + ".json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# EHR200 消融辅助指标（确定性，无 LLM）", "",
             f"题数：{len(ids)}", "",
             "| 方法 | C-ERec | C-WRec | KMR(ent) | KP cov | avg arity | max arity | 每单元金标实体 | source 数 | 实体数 | 边数 | ctx_chars | source 字符占比 |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    label = {"full": "路径版超图 + K-HNN", "full_dde": "路径版超图 + MLP(DDE)", "no_mlp": "超图 + arity（无打分器）", "graph_mlp": "普通图 graph_query + 路径版 DDE"}
    for name in names:
        r = report[name]
        lines.append(f"| {label.get(name, name)} | {r['c_erec']:.3f} | {r['c_wrec']:.3f} | "
                     f"{r['kmr_ent']:.3f} | {r['kp_cov']:.3f} | {r['arity_mean']:.2f} | "
                     f"{r['arity_max']:.2f} | {r['unit_ge_mean']:.3f} | {r['n_src']:.1f} | "
                     f"{r['n_ent']:.1f} | {r['n_edge']:.1f} | {int(r['ctx_chars'])} | "
                     f"{r['src_char_share']:.3f} |")
    Path(str(out_base) + ".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
