"""重新计算新 32 题检索覆盖：guideline_facts 是 LLM 自由改写短语，直接整串匹配几乎全 0；
这里改为“原文整串 或 关键数字/英文术语/中文 3-gram 命中”的证据覆盖，统一用于所有方法。"""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT  # noqa: E402
from three_layer import core as v2  # noqa: E402
from three_layer import budget as bmod  # noqa: E402
from three_layer import retrieve as nq  # noqa: E402

SETTING = "layer_14000_p4_g6_u4"
CFG = bmod.SETTINGS[SETTING]
MODES = nq.MODES
STOP_CHARS = set("的和与在为中为是及或可应需指等并其对将以于之有未不已时后前上下内外能会要就而旦但如若则因由从到较更最很非均各每该此")

def norm(s): return re.sub(r"\s+", "", str(s).lower())

def cue_tokens(fact):
    raw = " ".join(fact.get("aliases") or []) + " " + str(fact.get("name") or "")
    ns = norm(raw)
    nums = set()
    for m in re.finditer(r"\d+(?:\.\d+)?(?:[/~\-–—]\d+(?:\.\d+)?)*%?", ns):
        tok = m.group(0)
        if len(tok) >= 2 and re.search(r"\d", tok):
            nums.add(tok)
    engs = set()
    for m in re.finditer(r"[a-z][a-z0-9\-]{1,}", ns):
        tok = m.group(0)
        if len(tok) >= 3 and tok not in {"the","and","for","with","patients","patient","type","mmol","mmhg","mg","ml"}:
            engs.add(tok)
    # chinese 3-grams without stop chars
    zh = re.sub(r"[^一-鿿]", "", ns)
    tri = {zh[i:i+3] for i in range(len(zh)-2) if not any(ch in STOP_CHARS for ch in zh[i:i+3])}
    return nums, engs, tri

def fact_hit(fact, layer_norm, cues):
    for a in fact.get("aliases") or []:
        na = norm(a)
        if na and na in layer_norm:
            return True
    nums, engs, tri = cues
    if any(t in layer_norm for t in nums):
        return True
    if any(t in layer_norm for t in engs):
        return True
    if any(t in layer_norm for t in tri):
        return True
    return False

def coverage(q, struct):
    texts = v2.layer_texts(struct)
    out = {}; avail = []
    for layer in ("patient","guideline","umls"):
        facts = q["layer_facts"].get(layer) or []
        if not facts:
            out[layer] = {"coverage": None, "covered": [], "missing": [], "n": 0}
            continue
        flags = []
        for f in facts:
            cues = cue_tokens(f)
            flags.append(fact_hit(f, texts.get(layer, ""), cues))
        out[layer] = {
            "coverage": sum(flags)/len(flags),
            "covered": [f["name"] for f,ok in zip(facts,flags) if ok],
            "missing": [f["name"] for f,ok in zip(facts,flags) if not ok],
            "n": len(flags),
        }
        avail.append(layer)
    out["joint_full"] = all(out[l]["coverage"] >= 1.0 for l in avail)
    out["joint_mean"] = sum(out[l]["coverage"] for l in avail)/max(len(avail),1)
    out["umls_applicable"] = out["umls"]["coverage"] is not None
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(OUTPUT_ROOT / "three_layer" / "newq_retrieval" / "raw_results_new.json"))
    ap.add_argument("--out-dir", default=str(OUTPUT_ROOT / "three_layer" / "newq_retrieval"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    questions = nq.load_new_questions()
    per = {}
    for q in questions:
        qid = q["id"]; per[qid] = {}
        for mode in MODES:
            ctx, inc = bmod.format_budget(
                raw[qid][mode]["structured"],
                total_budget=CFG["total_budget"], layer_budgets=CFG["layer_budgets"],
                layer_notes=raw[qid][mode].get("layer_notes"))
            cov = coverage(q, inc)
            per[qid][mode] = {
                "layer_coverage": cov,
                "context_chars": len(ctx),
                "high_order_edges": sum(1 for e in inc.get("hyperedges", []) if len(e.get("entity_set") or []) >= 3),
            }
    rep = {}
    for mode in MODES:
        ss = [per[q][mode] for q in per]
        d = {}
        for k in ("patient","guideline"):
            d[k] = round(sum(s["layer_coverage"][k]["coverage"] for s in ss)/len(ss),3)
        uv = [s["layer_coverage"]["umls"]["coverage"] for s in ss if s["layer_coverage"]["umls"]["coverage"] is not None]
        d["umls"] = round(sum(uv)/len(uv),3) if uv else None
        d["umls_n"] = len(uv)
        d["joint_mean"] = round(sum(s["layer_coverage"]["joint_mean"] for s in ss)/len(ss),3)
        d["joint_full"] = sum(1 for s in ss if s["layer_coverage"]["joint_full"])
        d["context_chars"] = round(sum(s["context_chars"] for s in ss)/len(ss),0)
        d["high_order_edges"] = round(sum(s["high_order_edges"] for s in ss)/len(ss),1)
        rep[mode] = d
    out = {"setting": SETTING, "report": rep, "per_question": per,
           "note": "coverage uses cue matching (exact alias OR numeric/English/Chinese 3-gram cue)"}
    (out_dir / "summary_retrieval_new_robust.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["# 新 32 题检索覆盖（budget=layer_14000_p4_g6_u4）", "",
             "覆盖判定：整串匹配 或 数字/英文术语/中文 3-gram 线索命中（用于避免 LLM 改写 guideline_facts 导致整串匹配全 0）。",
             "", "| mode | P | G | U(applicable) | joint_full | joint_mean | ctx_chars | high_order_edges |",
             "|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        r=rep[mode]; u="NA" if r["umls"] is None else f"{r['umls']:.3f}(n={r['umls_n']})"
        lines.append(f"| {mode} | {r['patient']:.3f} | {r['guideline']:.3f} | {u} | {r['joint_full']}/{len(questions)} | "
                     f"{r['joint_mean']:.3f} | {int(r['context_chars'])} | {r['high_order_edges']} |")
    (out_dir / "summary_retrieval_new_robust.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
