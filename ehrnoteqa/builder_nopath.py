"""EHR200 消融：HyperRAG 两路 builder 原版顺序/arity（无路径打分）+ 第二种交付预算。

与 96_ehr_path_scorer.py 的唯一区别是“不做路径枚举/打分器”：超边直接按
ret200_hyperrag_builder.struct.json 的原版两路顺序取前 10 条（description
累计 ≤3200 token），实体取原版 builder 实体前 10 个，source 按所选超边
source_id 再补 builder text_units（累计 ≤3200 token）。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import EHR_CACHE, OUTPUT_ROOT, resolve  # noqa: E402
from graph_build.build_hypergraph import build_graph  # noqa: E402

SEP = "<SEP>"


def format_capped(st, layer_notes):
    out = [f"【层来源】{layer_notes}", "【患者层】"]
    for i, t in enumerate(st["sources"]):
        out.append(f"[Source {i+1}][patient] {t}")
    for e in st["entities"]:
        out.append(f"- [patient] {e.get('entity_name')} ({e.get('entity_type','UNKNOWN')}): {e.get('description','')}")
    for i, e in enumerate(st["hyperedges"]):
        out.append(
            f"[patient {i}] arity={len(e.get('entity_set') or [])} "
            f"entities={' | '.join(e.get('entity_set') or [])} "
            f"| desc={e.get('description','')} | kw={e.get('keywords','')} | w={e.get('weight')}"
        )
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--builder-struct", default=str(OUTPUT_ROOT / "ehrnoteqa" / "ret200_hyperrag_builder.struct.json"))
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset_200.json"))
    ap.add_argument("--raw", default=str(EHR_CACHE / "raw_200.jsonl"))
    ap.add_argument("--max-entities", type=int, default=10)
    ap.add_argument("--max-hyperedges", type=int, default=10)
    ap.add_argument("--max-source-tokens", type=int, default=3200)
    ap.add_argument("--max-relation-tokens", type=int, default=3200)
    ap.add_argument("--out-dir", default=str(OUTPUT_ROOT / "ehrnoteqa"))
    ap.add_argument("--prefix", default="ret200_hyperrag_builder_arity_token")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import tiktoken
    enc = tiktoken.encoding_for_model("gpt-4o")
    qlist = json.loads((ROOT / args.subset).read_text(encoding="utf-8"))
    qs = {q["id"]: q for q in qlist}
    ids = [q["id"] for q in qlist]
    if args.limit:
        ids = ids[: args.limit]
    builder_structs = json.loads((ROOT / args.builder_struct).read_text(encoding="utf-8"))

    need_chunks = set()
    for qid in ids:
        need_chunks.update(qs[qid]["chunks"].keys())
    raw = {}
    with (ROOT / args.raw).open(encoding="utf-8") as fh:
        for line in fh:
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("chunk_id") in need_chunks:
                raw[r["chunk_id"]] = r
    patient_graphs = {}
    for qid in ids:
        q = qs[qid]
        rows = [raw[c] for c in q["chunks"] if c in raw]
        g = build_graph(rows, summarize=None, enc=None, log=lambda *a: None)
        edge_src = {}
        for e in g["hyperedges"]:
            key = tuple(sorted(set(e.get("members") or [])))
            edge_src[key] = [c for c in (e.get("source_id") or "").split(SEP) if c]
        patient_graphs[qid] = {"edge_src": edge_src, "vertices": g["vertices"]}

    outs = []
    stats = []
    for qi, qid in enumerate(ids, 1):
        q = qs[qid]
        st0 = builder_structs[qid]
        edges = st0.get("hyperedges", [])
        ents_map = {str(e.get("entity_name")): dict(e) for e in st0.get("entities", [])}
        gverts = patient_graphs[qid]["vertices"]
        edge_src = patient_graphs[qid]["edge_src"]

        cand_edges = []
        seen = set()
        for e in edges:
            members = []
            for x in e.get("entity_set") or []:
                x = str(x)
                if x not in members:
                    members.append(x)
            if len(members) < 2:
                continue
            key = tuple(sorted(set(members)))
            if key in seen:
                continue
            seen.add(key)
            cand_edges.append({
                "entity_set": members,
                "description": e.get("description") or "",
                "keywords": e.get("keywords") or "",
                "weight": float(e.get("weight") or 0),
                "key": key,
            })
        # 原版顺序，直接取前 10 条；desc token 累计 ≤3200
        sel_edges = []
        rel_tok = 0
        for e in cand_edges:
            if len(sel_edges) >= args.max_hyperedges:
                break
            nt = len(enc.encode(e["description"] or ""))
            if sel_edges and rel_tok + nt > args.max_relation_tokens:
                continue
            sel_edges.append(e)
            rel_tok += nt

        # 原版 builder 实体顺序取前 10 个
        sel_entities = []
        for e in st0.get("entities", []):
            if len(sel_entities) >= args.max_entities:
                break
            sel_entities.append(dict(e))

        # source：所选超边 source_id → chunk，再补 builder text_units，累计 ≤3200 token
        chunk_ids = []
        for e in sel_edges:
            for cid in edge_src.get(e["key"], []):
                if cid in q["chunks"] and cid not in chunk_ids:
                    chunk_ids.append(cid)
        content_to_cid = {}
        for cid, c in q["chunks"].items():
            content_to_cid.setdefault(c.get("text", ""), cid)
        for tu in st0.get("text_units", []):
            txt = tu.get("content") or ""
            cid = content_to_cid.get(txt)
            if cid and cid not in chunk_ids:
                chunk_ids.append(cid)
        source_texts = []
        src_tok = 0
        for cid in chunk_ids:
            txt = q["chunks"][cid].get("text", "")
            nt = len(enc.encode(txt))
            if source_texts and src_tok + nt > args.max_source_tokens:
                break
            source_texts.append(txt)
            src_tok += nt

        st_deliv = {"sources": source_texts, "entities": sel_entities, "hyperedges": sel_edges}
        ctx = format_capped(st_deliv, "HyperRAG 两路合并 + 原版 arity/顺序（无打分器，patient graph）")
        outs.append({
            "id": qid, "patient_id": q.get("patient_id"), "question": q.get("question"),
            "choices": q.get("choices"), "answer": q.get("answer"),
            "category": q.get("category"), "num_notes": q.get("num_notes"),
            "chunks": {"__ctx__": {"text": ctx, "section": "hyperrag_builder_arity_token",
                                    "note": "hyperrag_builder_arity_token"}},
        })
        stats.append({
            "id": qid, "chars": len(ctx), "n_entities": len(sel_entities),
            "n_hyperedges": len(sel_edges), "n_sources": len(source_texts),
        })
        if qi % 20 == 0 or qi == len(ids):
            print(f"  [{qi}/{len(ids)}] {qid} chars={len(ctx)} ent={len(sel_entities)} "
                  f"edge={len(sel_edges)} src={len(source_texts)}", flush=True)

    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"{args.prefix}.json"
    p.write_text(json.dumps(outs, ensure_ascii=False, indent=1), encoding="utf-8")
    p.with_suffix(".stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {p}（{len(outs)} 题） chars={statistics.mean(s['chars'] for s in stats):.0f} "
          f"ent={statistics.mean(s['n_entities'] for s in stats):.1f} "
          f"edge={statistics.mean(s['n_hyperedges'] for s in stats):.1f} "
          f"src={statistics.mean(s['n_sources'] for s in stats):.1f}", flush=True)


if __name__ == "__main__":
    main()
