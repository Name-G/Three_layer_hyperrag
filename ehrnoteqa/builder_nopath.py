"""Build a no-scorer delivery using the original two-route candidate order.

Hyperedge selection keeps the candidate order and takes the first hyperedges
within the per-unit caps (at most 10 hyperedges, description <= 3200 tokens).
Entities keep the candidate order (at most 10).  Source chunks are mapped from
selected-edge source IDs and then filled from candidate text units up to the
3200-token source cap.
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
from common.run_spec import add_dataset_args, output_file, validate_dataset_size  # noqa: E402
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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--builder-struct", default="", help="Candidate structure JSON (default uses dataset identity)")
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset.json"))
    ap.add_argument("--raw", default=str(EHR_CACHE / "raw.jsonl"))
    ap.add_argument("--max-entities", type=int, default=10)
    ap.add_argument("--max-hyperedges", type=int, default=10)
    ap.add_argument("--max-source-tokens", type=int, default=3200)
    ap.add_argument("--max-relation-tokens", type=int, default=3200)
    ap.add_argument("--out-dir", default=str(OUTPUT_ROOT / "ehrnoteqa"))
    ap.add_argument("--limit", type=int, default=0)
    add_dataset_args(ap)
    args = ap.parse_args()
    out_root_ehr = OUTPUT_ROOT / "ehrnoteqa"
    if not args.builder_struct:
        args.builder_struct = str(output_file(out_root_ehr, args, "ret_hyperrag_builder").with_suffix(".struct.json"))

    import tiktoken
    enc = tiktoken.encoding_for_model("gpt-4o")
    qlist = json.loads((ROOT / args.subset).read_text(encoding="utf-8"))
    validate_dataset_size(args, len(qlist), "questions")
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
        # Keep candidate order: take up to 10 hyperedges and description tokens <= 3200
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

        # Keep candidate entity order: take up to 10 entities
        sel_entities = []
        for e in st0.get("entities", []):
            if len(sel_entities) >= args.max_entities:
                break
            sel_entities.append(dict(e))

        # Map selected-edge source IDs to chunks, then fill from candidate text units up to 3200 tokens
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
        ctx = format_capped(st_deliv, "two-route merged candidates in original order (no scorer, patient graph)")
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
    p = output_file(out_dir, args, "ret_hyperrag_builder_arity_token")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(outs, ensure_ascii=False, indent=1), encoding="utf-8")
    p.with_suffix(".stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {p}（{len(outs)} 题） chars={statistics.mean(s['chars'] for s in stats):.0f} "
          f"ent={statistics.mean(s['n_entities'] for s in stats):.1f} "
          f"edge={statistics.mean(s['n_hyperedges'] for s in stats):.1f} "
          f"src={statistics.mean(s['n_sources'] for s in stats):.1f}", flush=True)


if __name__ == "__main__":
    main()
