"""UMLS 语义锚定层：文本/码 → CUI，CUI → 相关概念（可按关系类型和语义类型过滤）。

依赖 `build_umls_index.py` 生成的 `anchor_db/umls_en.sqlite`（仅英文）。

两个接口：
    anchor(text, limit=10)          → [{"cui","str","sab","tty","exact"}]
    expand(cui, rela=None, sty=None) → [{"cui","str","rela","rel","sab","sty"}]

命令行：
    python scripts/umls_anchor.py anchor "type 2 diabetes mellitus"
    python scripts/umls_anchor.py expand C0011860 --rela may_treat,may_be_treated_by \
        --sty "Pharmacologic Substance" --limit 20
"""
from __future__ import annotations

import argparse
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "anchor_db/umls_en.sqlite"
WS = re.compile(r"\s+")


def norm(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[\"'`]", "", s)
    return WS.sub(" ", s)


def connect(db: Path = DB) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    return con


def anchor(text: str, limit: int = 10, con: sqlite3.Connection | None = None):
    con = con or connect()
    q = norm(text)
    qt = set(q.split())
    cand = {}

    def add(cui, s, sab, tty, ispref, exact):
        st = set(s.lower().split())
        jac = len(qt & st) / max(len(qt | st), 1)
        old = cand.get(cui)
        rec = dict(cui=cui, str=s, sab=sab, tty=tty, exact=exact, score=jac)
        if old is None or (old["exact"], old["score"], old["tty"] == "PT") < (
                rec["exact"], rec["score"], rec["tty"] == "PT"):
            cand[cui] = rec

    # 1) 精确（归一化后完全相等）
    for cui, s, sab, tty, ispref in con.execute(
            "SELECT cui,str,sab,tty,ispref FROM names WHERE str_norm=? "
            "ORDER BY (ispref='Y') DESC, (tty='PT') DESC LIMIT 200", (q,)).fetchall():
        add(cui, s, sab, tty, ispref, True)

    # 2) 包含：要求所有词（含数字）都出现，按 Jaccard 排序
    toks = [t for t in q.split() if t]
    if toks:
        seed = max(toks, key=len)
        for cui, s, sab, tty, ispref in con.execute(
                "SELECT cui,str,sab,tty,ispref FROM names WHERE str_norm LIKE ? "
                "LIMIT 5000", ("%" + seed + "%",)).fetchall():
            st = set(s.lower().split())
            if qt <= st:
                add(cui, s, sab, tty, ispref, False)

    out = sorted(cand.values(),
                 key=lambda r: (-int(r["exact"]), -r["score"], r["tty"] != "PT", len(r["str"])))
    return out[:limit]


def expand(cui: str, rela=None, sty=None, limit: int = 50,
           con: sqlite3.Connection | None = None):
    con = con or connect()
    sql = ("SELECT cui1,cui2,rel,rela,sab FROM rel WHERE (cui1=? OR cui2=?)")
    params = [cui, cui]
    if rela:
        sql += " AND rela IN (%s)" % ",".join("?" * len(rela))
        params += list(rela)
    sql += " LIMIT 5000"
    rows = con.execute(sql, params).fetchall()

    out, seen = [], set()
    cache_n, cache_s = {}, {}
    for c1, c2, rel, r, sab in rows:
        other = c2 if c1 == cui else c1
        key = (other, r)
        if key in seen:
            continue
        seen.add(key)
        if other not in cache_n:
            # 药物优先显示成分名（TTY=IN，通常来自 RXNORM/ATC/NDDF），避免
            # SNOMED 的 "xxx-containing product" 同义词把成分说成产品
            cache_n[other] = con.execute(
                "SELECT str FROM names WHERE cui=? ORDER BY (tty='IN') DESC, "
                "(sab='RXNORM') DESC, (tty='PT') DESC LIMIT 1", (other,)).fetchone()
            cache_s[other] = [x[0] for x in con.execute(
                "SELECT sty FROM sty WHERE cui=?", (other,)).fetchall()]
        stys = cache_s[other]
        if sty and not (set(sty) & set(stys)):
            continue
        out.append(dict(cui=other, str=(cache_n[other][0] if cache_n[other] else ""),
                        rela=r, rel=rel, sab=sab, sty=stys))
        if len(out) >= limit:
            break
    return out


def atc_class(prefix: str, tty=("IN",), con: sqlite3.Connection | None = None):
    """按 ATC 类目取药物（成分级）。例如 atc_class('A10') 取降糖药。"""
    con = con or connect()
    rows = con.execute(
        "SELECT code,cui,str,tty FROM atc WHERE code LIKE ? ORDER BY code",
        (prefix + "%",)).fetchall()
    out, seen = [], set()
    for code, cui, s, t in rows:
        if tty and t not in tty:
            continue
        if cui in seen:
            continue
        seen.add(cui)
        out.append(dict(code=code, cui=cui, str=s, tty=t))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["anchor", "expand", "atc"])
    ap.add_argument("text")
    ap.add_argument("--rela", default="", help="逗号分隔的关系名，如 may_treat,may_be_treated_by")
    ap.add_argument("--sty", default="", help="逗号分隔的语义类型过滤")
    ap.add_argument("--tty", default="IN", help="atc 命令的 TTY 过滤（默认 IN，空串表示不过滤）")
    ap.add_argument("--limit", type=int, default=20)
    args = ap.parse_args()

    if args.cmd == "atc":
        tt = tuple(x for x in args.tty.split(",") if x) or None
        for r in atc_class(args.text, tty=tt, con=connect())[: args.limit]:
            print(f"{r['code']}  {r['cui']}  {r['str'][:60]:<60} [{r['tty']}]")
        return

    if args.cmd == "anchor":
        for r in anchor(args.text, args.limit):
            print(f"{r['cui']}  {r['str'][:70]:<70} [{r['sab']}/{r['tty']}] exact={r['exact']}")
    else:
        rela = [x.strip() for x in args.rela.split(",") if x.strip()] or None
        sty = [x.strip() for x in args.sty.split(",") if x.strip()] or None
        for r in expand(args.text, rela=rela, sty=sty, limit=args.limit):
            print(f"{r['cui']}  {r['str'][:60]:<60} rela={r['rela']:<22} sab={r['sab']:<14} "
                  f"sty={';'.join(r['sty'])[:50]}")


if __name__ == "__main__":
    main()
