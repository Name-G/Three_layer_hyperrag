"""Graph-query baseline retrieval for EHRNoteQA.

The same per-patient hypergraph storage is queried with the graph query mode:
only high-level keywords query the relationship index, only binary edges are
kept, edges are ordered by rank and weight, and edge, entity and source limits
are applied by the query parameters.  Cached keywords are supplied to the
query routine without calling an external LLM.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import csv
import importlib.util
import io
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import EHR_CACHE, OUTPUT_ROOT, resolve  # noqa: E402
from common.run_spec import add_dataset_args, output_file, validate_dataset_size  # noqa: E402
from hyperrag.base import QueryParam  # noqa: E402
from hyperrag.operate import graph_query  # noqa: E402
from graph_build.build_hypergraph import build_graph  # noqa: E402
from ehrnoteqa import builder as b91  # noqa: E402

SECTION_RE = {
    "entities": re.compile(r"-----Entities-----\s*```csv\s*(.*?)\s*```", re.S),
    "hyperedge": re.compile(r"-----Relationships-----\s*```csv\s*(.*?)\s*```", re.S),
    "sources": re.compile(r"-----Sources-----\s*```csv\s*(.*?)\s*```", re.S),
}


def parse_section(text, pat):
    m = pat.search(text or "")
    if not m:
        return []
    rows = list(csv.reader(io.StringIO(m.group(1))))
    if len(rows) <= 1:
        return []
    header = [c.strip() for c in rows[0]]
    out = []
    for r in rows[1:]:
        if len(r) < len(header):
            r = r + [""] * (len(header) - len(r))
        out.append({header[i]: r[i] for i in range(len(header))})
    return out


def parse_context(ctx: str):
    ents, edges, srcs = [], [], []
    for row in parse_section(ctx, SECTION_RE["entities"]):
        name = (row.get("entity") or "").strip()
        if not name:
            continue
        ents.append({
            "entity_name": name,
            "entity_type": (row.get("type") or "UNKNOWN").strip(),
            "description": row.get("description") or "",
            "additional_properties": row.get("additional properties") or "",
            "rank": row.get("rank") or "",
            "_layers": ["patient"],
        })
    for row in parse_section(ctx, SECTION_RE["hyperedge"]):
        es = (row.get("entity set") or "").strip()
        try:
            members = list(ast.literal_eval(es))
        except Exception:
            members = [x.strip().strip("'\"") for x in es.strip("()[]").split(",") if x.strip()]
        if len(members) < 2:
            continue
        try:
            weight = float(row.get("weight") or 0)
        except Exception:
            weight = 0.0
        edges.append({
            "entity_set": [str(x) for x in members],
            "description": row.get("description") or "",
            "keywords": row.get("keywords") or "",
            "weight": weight,
            "rank": row.get("rank") or len(members),
            "_layers": ["patient"],
        })
    for row in parse_section(ctx, SECTION_RE["sources"]):
        content = row.get("content") or ""
        if content:
            srcs.append({"content": content, "_layer": "patient", "_layers": ["patient"]})
    return {"entities": ents, "hyperedges": edges, "text_units": srcs}


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset.json"))
    ap.add_argument("--raw", default=str(EHR_CACHE / "raw.jsonl"))
    ap.add_argument("--keywords", default=str(EHR_CACHE / "keywords.json"))
    ap.add_argument("--out", default="", help="Output JSON path (default includes dataset identity)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--emb-batch", type=int, default=16)
    add_dataset_args(ap)
    args = ap.parse_args()

    from common.embedder import Embedder

    qs = json.loads((ROOT / args.subset).read_text(encoding="utf-8"))
    validate_dataset_size(args, len(qs), "questions")
    ids = [q["id"] for q in qs]
    if args.limit:
        ids = ids[: args.limit]
    qs = {q["id"]: q for q in qs}
    kws = json.loads((ROOT / args.keywords).read_text(encoding="utf-8"))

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
    print(f"questions {len(ids)}; raw chunks {len(raw)}/{len(need_chunks)}", flush=True)

    t0 = time.time()
    graphs = {}
    ent_texts, rel_texts = [], []
    ent_index, rel_index = {}, {}
    for qid in ids:
        q = qs[qid]
        rows = [raw[c] for c in q["chunks"] if c in raw]
        g = build_graph(rows, summarize=None, enc=None, log=lambda *a: None)
        graphs[qid] = g
        for name, v in g["vertices"].items():
            txt = str(name) + (v.get("description") or "")
            if txt not in ent_index:
                ent_index[txt] = len(ent_texts); ent_texts.append(txt)
        for e in g["hyperedges"]:
            key = tuple(sorted(set(e.get("members") or [])))
            txt = (e.get("keywords") or "") + str(key) + (e.get("description") or "")
            if txt not in rel_index:
                rel_index[txt] = len(rel_texts); rel_texts.append(txt)
    print(f"graphs built {time.time()-t0:.1f}s; unique ent {len(ent_texts)} / rel {len(rel_texts)}", flush=True)

    emb = Embedder(device=args.device, batch_size=args.emb_batch)
    t1 = time.time()
    ent_mat = b91.encode_chunked(emb, ent_texts) if ent_texts else np.zeros((0, 1024), np.float32)
    ent_mat = ent_mat / np.clip(np.linalg.norm(ent_mat, axis=1, keepdims=True), 1e-9, None)
    print(f"entity texts encoded {time.time()-t1:.1f}s", flush=True)
    t2 = time.time()
    rel_mat = b91.encode_chunked(emb, rel_texts) if rel_texts else np.zeros((0, 1024), np.float32)
    rel_mat = rel_mat / np.clip(np.linalg.norm(rel_mat, axis=1, keepdims=True), 1e-9, None)
    print(f"relation texts encoded {time.time()-t2:.1f}s", flush=True)

    qparam = QueryParam(mode="graph", only_need_context=True, return_type="json")
    out, structs, stats = [], {}, []
    for qi, qid in enumerate(ids, 1):
        q = qs[qid]
        g = graphs[qid]
        names = list(g["vertices"])
        edges = g["hyperedges"]
        ent_items = [{"entity_name": n, "__id__": "ent-" + n} for n in names]
        rel_items, rel_row_idx = [], []
        for i, e in enumerate(edges):
            key = tuple(sorted(set(e.get("members") or [])))
            rel_items.append({"id_set": key, "__id__": "rel-" + str(i)})
            rel_txt = (e.get("keywords") or "") + str(key) + (e.get("description") or "")
            rel_row_idx.append(rel_index[rel_txt])
        ent_row_idx = [ent_index[str(n) + (g["vertices"][n].get("description") or "")] for n in names]
        ent_rows = np.stack([ent_mat[i] for i in ent_row_idx]) if ent_row_idx else np.zeros((0, 1024), np.float32)
        rel_rows = np.stack([rel_mat[i] for i in rel_row_idx]) if rel_row_idx else np.zeros((0, 1024), np.float32)
        graph = b91.SimpleHypergraph(g)
        chunks_db = b91.SimpleChunks(q["chunks"])
        ent_vdb = b91.SimpleVDB(ent_items, ent_rows, emb, "entity")
        rel_vdb = b91.SimpleVDB(rel_items, rel_rows, emb, "relation")

        kw = kws.get(qid) or {}
        cur_kw = {"ll": kw.get("ll") or [], "hl": kw.get("hl") or []}
        async def fake_llm(prompt, **kwargs):
            return json.dumps({
                "low_level_keywords": cur_kw["ll"],
                "high_level_keywords": cur_kw["hl"],
            }, ensure_ascii=False)

        ctx = await graph_query(
            q["question"], graph, ent_vdb, rel_vdb, chunks_db, qparam,
            {"llm_model_func": fake_llm},
        )
        if not isinstance(ctx, str):
            ctx = ""
        st = parse_context(ctx)
        structs[qid] = st
        out.append(dict(id=qid, patient_id=q.get("patient_id"), question=q["question"],
                        choices=q["choices"], answer=q["answer"],
                        category=q.get("category"), num_notes=q.get("num_notes"),
                        chunks={"__ctx__": {"text": ctx, "section": "hyperrag_graph_query",
                                            "note": "hyperrag_graph_query"}}))
        stats.append(dict(id=qid, chars=len(ctx), n_ent=len(st["entities"]),
                          n_edges=len(st["hyperedges"]), n_src=len(st["text_units"])))
        if qi % 20 == 0 or qi == len(ids):
            print(f"  [{qi}/{len(ids)}] {qid} ctx={len(ctx)} ent={len(st['entities'])} "
                  f"edge={len(st['hyperedges'])} src={len(st['text_units'])}", flush=True)

    p = resolve(args.out) if args.out else output_file(OUTPUT_ROOT / "ehrnoteqa", args, "ret_hyperrag_graph_query")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    p.with_suffix(".stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    p.with_suffix(".struct.json").write_text(json.dumps(structs, ensure_ascii=False, indent=1), encoding="utf-8")
    import statistics
    print(f"已写 {p}（{len(out)} 题）")
    print(f"平均字符 {statistics.mean(x['chars'] for x in stats):.0f} 实体 {statistics.mean(x['n_ent'] for x in stats):.1f} "
          f"边 {statistics.mean(x['n_edges'] for x in stats):.1f} 源 {statistics.mean(x['n_src'] for x in stats):.1f}")


if __name__ == "__main__":
    asyncio.run(main())
