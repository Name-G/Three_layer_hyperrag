"""Normalize entity-to-UMLS links without calling an LLM.

Some translations are valid but miss anchoring due to punctuation, hyphenation
or case differences; this script performs conservative normalization lookups.
"""
from __future__ import annotations
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import THREE_LAYER_ROOT, resolve  # noqa: E402
from graph_build.umls_anchor import anchor  # noqa: E402

LINKS = THREE_LAYER_ROOT / "processed" / "umls_entity_links.json"
STOP = {"to", "of", "the", "and", "for", "in", "a", "an", "or"}


def variants(text: str):
    out = []
    base = text.strip()
    out.append(base)
    for s in (base, base.lower()):
        out.append(s)
        out.append(s.replace("-", " ").replace("_", " ").replace("/", " "))
        out.append(" ".join(t for t in re.split(r"\s+", s) if t.lower() not in STOP))
        out.append(" ".join(t for t in re.split(r"\s+", s.replace("-", " ").replace("/", " ")) if t.lower() not in STOP))
    seen, res = set(), []
    for x in out:
        x = re.sub(r"\s+", " ", x).strip()
        if x and x not in seen:
            seen.add(x)
            res.append(x)
    return res


def find_match(translation: str):
    for v in variants(translation):
        try:
            cands = anchor(v, limit=5)
        except Exception:
            cands = []
        if not cands:
            continue
        c = cands[0]
        if c.get("exact") or c.get("score", 0) >= 0.75:
            return {"cui": c["cui"], "str": c["str"], "sab": c.get("sab"),
                    "tty": c.get("tty"), "exact": bool(c.get("exact")),
                    "score": c.get("score"), "query_variant": v}
    return None


MANUAL = {
    # 精确锚定的补充（已人工核对 UMLS 2026AB 名称）
    "尿微量白蛋白/肌酐比值": ("urine albumin/creatinine ratio", {"cui": "C0455271", "str": "Urine albumin/creatinine ratio", "sab": "MDR", "tty": "PT", "exact": True, "score": 1.0}),
    "低密度脂蛋白胆固醇": ("Low density lipoprotein cholesterol", {"cui": "C0023824", "str": "Low Density Lipoprotein Cholesterol", "sab": "MTH", "tty": "PT", "exact": True, "score": 1.0}),
    "高密度脂蛋白胆固醇": ("High density lipoprotein cholesterol", {"cui": "C0023822", "str": "High Density Lipoprotein Cholesterol", "sab": "MTH", "tty": "PT", "exact": True, "score": 1.0}),
    "踝臂指数": ("Ankle brachial pressure index", {"cui": "C1276055", "str": "Ankle brachial pressure index", "sab": "SNOMEDCT_US", "tty": "PT", "exact": True, "score": 1.0}),
}


def main():
    links = json.loads(LINKS.read_text(encoding="utf-8"))
    added = 0
    for ent, rec in links.items():
        if rec is None:
            continue
        if rec.get("match"):
            continue
        if ent in MANUAL:
            tr, match = MANUAL[ent]
            rec["translation"] = tr
            rec["match"] = match
            added += 1
            continue
        tr = rec.get("translation")
        if isinstance(tr, str) and tr.strip():
            m = find_match(tr)
            if m:
                rec["match"] = m
                added += 1
    LINKS.write_text(json.dumps(links, ensure_ascii=False, indent=1), encoding="utf-8")
    n = sum(1 for v in links.values() if isinstance(v, dict) and v.get("match"))
    print(f"normalized added={added} matched={n}/{len(links)}")


if __name__ == "__main__":
    main()
