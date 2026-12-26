"""为三层 CKM 实验构建 中文实体 -> 英文 UMLS 概念 -> CUI 的锚定表与概念卡片。

输入实体：患者层 8 个超图的所有实体名 + 指南层与患者层精确重名的实体。
做法：
  1) 过滤明显非临床/数值/噪声字符串；
  2) 本地 LLM 批量把中文实体翻译成标准英文 UMLS 概念名（无法确定输出 null）；
  3) 用 umls_anchor.anchor() 在 umls_en.sqlite 上做精确/包含匹配校验，保留候选；
  4) 生成 concept card（CUI、首选名、语义类型、ATC、部分关系、MRDEF 英文定义）；
     结果写 outputs/ckm_three_layer/umls_entity_links.json 和 umls_concept_cards.json。

用法：
  cd DynKGRAG
  python -u experiments/hyperretriever_transfer/92_build_umls_links.py --concurrency 2
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402
from hyperdb import HypergraphDB  # noqa: E402
from config import THREE_LAYER_ROOT, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, resolve  # noqa: E402
from graph_build.umls_anchor import anchor  # noqa: E402

DB_ROOT = THREE_LAYER_ROOT / "Patient_database"
GUIDE_ROOT = THREE_LAYER_ROOT / "CKM_database"
UMLS_DB = THREE_LAYER_ROOT / "files" / "UMLS" / "anchor_db" / "umls_en.sqlite"
MRDEF = THREE_LAYER_ROOT / "files" / "UMLS" / "2026AB" / "META" / "MRDEF.RRF"
OUT_DIR = THREE_LAYER_ROOT / "processed"


def load_graph_vertices(path: Path) -> set[str]:
    hg = HypergraphDB()
    hg.load(str(path))
    return set(hg.all_v)


def collect_entities() -> list[str]:
    pv, gv = set(), set()
    for d in sorted(DB_ROOT.iterdir()):
        p = d / "hypergraph_chunk_entity_relation.hgdb"
        if p.exists():
            pv |= load_graph_vertices(p)
    for d in sorted(GUIDE_ROOT.iterdir()):
        p = d / "hypergraph_chunk_entity_relation.hgdb"
        if p.exists():
            gv |= load_graph_vertices(p)
    overlap = pv & gv
    # 所有患者实体 + 指南重名实体（后者已包含于患者实体交集）
    return sorted(pv | overlap)


def candidate_ok(s: str) -> bool:
    s = s.strip()
    if not (2 <= len(s) <= 26):
        return False
    if '"' in s or "ENTITY" in s.upper():
        return False
    if re.fullmatch(r"[\d\s.,:：/\\%()\-+×^~<>≤≥]+", s):
        return False
    if not re.search(r"[A-Za-z一-鿿]", s):
        return False
    # 跳过明显日期/纯测量单位开头
    if re.match(r"^\d{4}[年./-]", s):
        return False
    if re.search(r"^[0-9.]+(?:MMHG|KG|CM|MMOL|MG|%|次/分|岁|天|年|周|个月)", s, re.I):
        return False
    return True


def parse_json_obj(text: str) -> dict:
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        return json.loads(text)
    except Exception:
        pass
    i, j = text.find("{"), text.rfind("}")
    if i >= 0 and j > i:
        return json.loads(text[i : j + 1])
    raise ValueError("no json")


async def translate_batch(client: AsyncOpenAI, terms: list[str], batch_no: int, model: str | None = None) -> dict:
    prompt = (
        "请将下面的中文临床术语/实体翻译成最标准的英文 UMLS 概念名（优先常用英文医学名，"
        "不要解释，不要添加知识）。只输出 JSON 对象，key 为原中文，value 为英文概念名；"
        "如果它不是可映射到 UMLS 概念的临床术语，value 用 null。\n"
        + json.dumps(terms, ensure_ascii=False)
    )
    last = None
    for attempt in range(4):
        try:
            r = await client.chat.completions.create(
                model=model or LLM_MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=4096,
                temperature=0 if attempt < 2 else 0.3,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            txt = r.choices[0].message.content or ""
            obj = parse_json_obj(txt)
            if isinstance(obj, dict):
                return obj
        except Exception as e:
            last = e
            await asyncio.sleep(2)
    print(f"[warn] batch {batch_no} failed: {last}", flush=True)
    return {t: None for t in terms}


def pick_match(translation: str):
    if not translation or not isinstance(translation, str):
        return None
    try:
        cands = anchor(translation, limit=5)
    except Exception:
        cands = []
    if not cands:
        return None
    # 优先 exact；否则允许较高包含匹配（score>=0.8）
    exact = [c for c in cands if c.get("exact")]
    pool = exact or [c for c in cands if c.get("score", 0) >= 0.8]
    if not pool:
        return None
    c = pool[0]
    return {
        "cui": c["cui"],
        "str": c["str"],
        "sab": c.get("sab"),
        "tty": c.get("tty"),
        "exact": bool(c.get("exact")),
        "score": c.get("score"),
    }


def build_cards(links: dict) -> dict:
    cuis = sorted({v["match"]["cui"] for v in links.values() if v.get("match")})
    if not cuis:
        return {}
    con = sqlite3.connect(f"file:{UMLS_DB}?mode=ro", uri=True)
    cards = {c: {"cui": c, "names": [], "sty": [], "atc": [], "relations": [], "definitions": []}
             for c in cuis}
    for c in cuis:
        rows = con.execute(
            "SELECT str,sab,tty,ispref FROM names WHERE cui=? ORDER BY (ispref='Y') DESC, (tty='PT') DESC, (sab='RXNORM') DESC LIMIT 12",
            (c,),
        ).fetchall()
        if rows:
            cards[c]["preferred_name"] = rows[0][0]
        cards[c]["names"] = [{"str": r[0], "sab": r[1], "tty": r[2]} for r in rows[:8]]
        cards[c]["sty"] = [r[0] for r in con.execute("SELECT sty FROM sty WHERE cui=?", (c,)).fetchall()]
        try:
            cards[c]["atc"] = [
                {"code": r[0], "str": r[1], "tty": r[2]}
                for r in con.execute("SELECT code,str,tty FROM atc WHERE cui=? LIMIT 8", (c,)).fetchall()
            ]
        except Exception:
            pass
        rels = con.execute(
            "SELECT cui1,cui2,rela,rel,sab FROM rel WHERE (cui1=? OR cui2=?) LIMIT 200",
            (c, c),
        ).fetchall()
        seen = set()
        out_rels = []
        for c1, c2, rela, rel, sab in rels:
            other = c2 if c1 == c else c1
            key = (other, rela or rel)
            if key in seen:
                continue
            seen.add(key)
            row = con.execute(
                "SELECT str FROM names WHERE cui=? ORDER BY (tty='IN') DESC, (sab='RXNORM') DESC, (tty='PT') DESC LIMIT 1",
                (other,),
            ).fetchone()
            out_rels.append({"other_cui": other, "other_name": row[0] if row else None,
                             "rela": rela, "rel": rel, "sab": sab})
            if len(out_rels) >= 12:
                break
        cards[c]["relations"] = out_rels
    con.close()

    # 英文定义：扫描 MRDEF 只取 CUI 命中的行，优先 MSH/NCI/CSP/SNOMEDCT_US
    wanted = set(cards)
    if MRDEF.exists() and wanted:
        pref_sab = {"MSH": 0, "NCI": 1, "CSP": 2, "SNOMEDCT_US": 3, "NORD": 4, "HPO": 5}
        with open(MRDEF, encoding="utf-8", errors="replace") as f:
            for line in f:
                p = line.rstrip("\n").split("|")
                if len(p) < 6 or p[0] not in wanted:
                    continue
                # MRDEF: CUI|AUI|SAB|SUPPRESS|DEF|...
                sab, definition = p[2], p[4]
                if sab not in pref_sab:
                    continue
                cards[p[0]]["definitions"].append({"sab": sab, "text": definition})
        for c in cards:
            defs = sorted(cards[c]["definitions"], key=lambda x: pref_sab.get(x["sab"], 99))
            # 去重并保留前 2 条，优先较短英文
            uniq = []
            seen = set()
            for d in defs:
                if d["text"] in seen:
                    continue
                seen.add(d["text"])
                uniq.append(d)
            cards[c]["definitions"] = uniq[:2]
            cards[c]["definition"] = uniq[0]["text"] if uniq else ""
    return cards


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=25)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--patient-db", default="")
    ap.add_argument("--guide-db", default="")
    ap.add_argument("--umls-db", default="")
    ap.add_argument("--mrdef", default="")
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    args = ap.parse_args()

    global DB_ROOT, GUIDE_ROOT, UMLS_DB, MRDEF
    if args.patient_db: DB_ROOT = Path(args.patient_db)
    if args.guide_db: GUIDE_ROOT = Path(args.guide_db)
    if args.umls_db: UMLS_DB = Path(args.umls_db)
    if args.mrdef: MRDEF = Path(args.mrdef)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    links_path = out_dir / "umls_entity_links.json"

    if links_path.exists():
        links = json.loads(links_path.read_text(encoding="utf-8"))
    else:
        links = {}

    raw_entities = collect_entities()
    candidates = [e for e in raw_entities if candidate_ok(e)]
    print(f"entities total={len(raw_entities)} candidates={len(candidates)} cached={len(links)}", flush=True)
    todo = [e for e in candidates if e not in links]
    print(f"todo={len(todo)}", flush=True)

    client = AsyncOpenAI(api_key=LLM_API_KEY, base_url=args.base_url, timeout=180)
    batches = [todo[i : i + args.batch_size] for i in range(0, len(todo), args.batch_size)]
    sem = asyncio.Semaphore(args.concurrency)
    lock = asyncio.Lock()
    done_batches = 0

    async def run_batch(idx, terms):
        nonlocal done_batches
        async with sem:
            obj = await translate_batch(client, terms, idx, args.model)
        async with lock:
            for t in terms:
                tr = obj.get(t)
                if isinstance(tr, str):
                    tr = tr.strip()
                    if not tr or tr.lower() in ("null", "none"):
                        tr = None
                else:
                    tr = None
                match = pick_match(tr) if tr else None
                links[t] = {"translation": tr, "match": match}
            done_batches += 1
            if done_batches % 4 == 0 or done_batches == len(batches):
                links_path.write_text(json.dumps(links, ensure_ascii=False, indent=1), encoding="utf-8")
                n_match = sum(1 for v in links.values() if v.get("match"))
                print(f"[progress] batches {done_batches}/{len(batches)} entities={len(links)} matched={n_match}", flush=True)

    await asyncio.gather(*[run_batch(i, b) for i, b in enumerate(batches)])
    links_path.write_text(json.dumps(links, ensure_ascii=False, indent=1), encoding="utf-8")

    # 只对候选实体里有 match 的生成卡片
    matched_links = {k: v for k, v in links.items() if v.get("match")}
    cards = build_cards(matched_links)
    (out_dir / "umls_concept_cards.json").write_text(
        json.dumps(cards, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"matched={len(matched_links)} cuis={len(cards)} cards -> {out_dir}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
