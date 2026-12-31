"""Deterministic auxiliary metrics for EHRNoteQA ablation deliveries.

Metrics include gold-entity coverage, context word recall, KMR, key-point
coverage, delivery composition, mean/max hyperedge arity and source character
share.  No LLM is called.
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
from common.run_spec import add_dataset_args, output_file, validate_dataset_size  # noqa: E402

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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset.json"))
    ap.add_argument("--graphfile", default=str(EHR_CACHE / "graph.json"))
    ap.add_argument("--full", default="", help="Full path-scorer delivery (default uses dataset identity)")
    ap.add_argument("--no-mlp", default="", help="No-scorer delivery (default uses dataset identity)")
    ap.add_argument("--graph-mlp", default="", help="Graph baseline + path scorer delivery")
    ap.add_argument("--out", default="", help="Output JSON path (default uses dataset identity)")
    add_dataset_args(ap)
    args = ap.parse_args()
    out_root = OUTPUT_ROOT / "ehrnoteqa"
    if not args.full:
        args.full = str(output_file(out_root, args, "ret_hyperrag_path", "mlp_dde"))
    if not args.no_mlp:
        args.no_mlp = str(output_file(out_root, args, "ret_hyperrag_builder_arity_token"))
    if not args.graph_mlp:
        args.graph_mlp = str(output_file(out_root, args, "ret_hyperrag_graph_path", "mlp_dde"))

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

    qlist = json.loads(resolve(args.subset).read_text(encoding="utf-8"))
    validate_dataset_size(args, len(qlist), "questions")
    qs = {q["id"]: q for q in qlist}
    sources = {
        "full": args.full,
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
    p = resolve(args.out) if args.out else output_file(out_root, args, "ablation_metrics")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# EHRNoteQA ablation metrics ({args.dataset_name}_{args.dataset_size})", "",
             f"n = {len(ids)}", "",
             "| method | C-ERec | C-WRec | KMR(ent) | KP cov | avg arity | max arity | gold entities/unit | sources | entities | edges | ctx_chars | source char share |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    label = {"full": "Path hypergraph + DDE", "no_mlp": "Hypergraph + arity (no scorer)", "graph_mlp": "Graph query + path DDE"}
    for name in names:
        r = report[name]
        lines.append(f"| {label.get(name, name)} | {r['c_erec']:.3f} | {r['c_wrec']:.3f} | "
                     f"{r['kmr_ent']:.3f} | {r['kp_cov']:.3f} | {r['arity_mean']:.2f} | "
                     f"{r['arity_max']:.2f} | {r['unit_ge_mean']:.3f} | {r['n_src']:.1f} | "
                     f"{r['n_ent']:.1f} | {r['n_edge']:.1f} | {int(r['ctx_chars'])} | "
                     f"{r['src_char_share']:.3f} |")
    p.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
