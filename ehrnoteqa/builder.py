"""Build candidate structures with the two-route hypergraph retrieval builder.

For each question, the patient graph is rebuilt from that question's cached
chunks.  Two retrieval routes are executed with the configured query limits:

  entity route   : entities from low-level keywords -> hyperedges and sources
  relation route : hyperedges from high-level keywords -> entities and sources

The merged, deduplicated structure is saved for path scoring.  Input paths and
the dataset identity are supplied by the user on the command line.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import EHR_CACHE, OUTPUT_ROOT, resolve  # noqa: E402
from common.run_spec import add_dataset_args, output_file, validate_dataset_size  # noqa: E402
from hyperrag.base import QueryParam  # noqa: E402
from hyperrag.operate import (  # noqa: E402
    _build_entity_query_context,
    _build_relation_query_context,
    combine_contexts,
)
from graph_build.build_hypergraph import build_graph  # noqa: E402

SEP = "<SEP>"


class SimpleHypergraph:
    def __init__(self, g: dict):
        self.vertices = {}
        for name, v in g["vertices"].items():
            self.vertices[name] = {
                "entity_name": name,
                "entity_type": v.get("type") or "UNKNOWN",
                "description": v.get("description") or "UNKNOWN",
                "additional_properties": v.get("props") or "UNKNOWN",
                "source_id": v.get("source_id") or "",
            }
        self.edges = {}
        self.adj = defaultdict(set)
        for e in g["hyperedges"]:
            key = tuple(sorted(set(e.get("members") or [])))
            self.edges[key] = {
                "description": e.get("description") or "",
                "keywords": e.get("keywords") or "",
                "source_id": e.get("source_id") or "",
                "weight": float(e.get("weight") or 0.0),
            }
            for m in key:
                self.adj[m].add(key)

    async def has_vertex(self, v_id):
        return v_id in self.vertices

    async def has_hyperedge(self, e_tuple):
        return tuple(sorted(set(e_tuple))) in self.edges

    async def get_vertex(self, v_id, default=None):
        return self.vertices.get(v_id, default)

    async def get_hyperedge(self, e_tuple, default=None):
        return self.edges.get(tuple(sorted(set(e_tuple))), default)

    async def vertex_degree(self, v_id):
        return len(self.adj.get(v_id, ()))

    async def hyperedge_degree(self, e_tuple):
        return len(set(e_tuple))

    async def get_nbr_e_of_vertex(self, v_id):
        return self.adj.get(v_id, set())

    async def get_nbr_v_of_hyperedge(self, e_tuple):
        return list(tuple(sorted(set(e_tuple))))

    async def get_nbr_v_of_vertex(self, v_id, exclude_self=True):
        out = set()
        for e in self.adj.get(v_id, ()):
            out.update(e)
        if exclude_self:
            out.discard(v_id)
        return out


class SimpleChunks:
    def __init__(self, chunks: dict):
        self.data = {cid: {"content": c.get("text", "")} for cid, c in chunks.items()}

    async def get_by_id(self, cid):
        return self.data.get(cid)

    async def get_by_ids(self, ids, fields=None):
        return [self.data.get(i) for i in ids]


class SimpleVDB:
    """Minimal vector store with cosine top-k and a similarity threshold."""

    def __init__(self, items: list[dict], matrix: np.ndarray, embedder, kind: str, threshold=0.2):
        self.items = items
        self.M = matrix
        self.embedder = embedder
        self.kind = kind
        self.threshold = threshold

    async def query(self, query_text: str, top_k: int = 60):
        qv = self.embedder.encode_one(query_text)
        qv = qv / max(float(np.linalg.norm(qv)), 1e-9)
        sims = self.M @ qv
        idx = np.where(sims >= self.threshold)[0]
        order = idx[np.argsort(-sims[idx])][:top_k]
        out = []
        for i in order:
            item = dict(self.items[int(i)])
            item["distance"] = float(sims[int(i)])
            item["__metrics__"] = float(sims[int(i)])
            out.append(item)
        return out


def encode_chunked(emb, texts, chunk=512):
    import torch
    outs = []
    use_cuda = torch.cuda.is_available() and str(getattr(emb, "device", "")).startswith("cuda")
    for i in range(0, len(texts), chunk):
        batch = texts[i:i + chunk]
        try:
            arr = emb.encode(batch)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower() and use_cuda:
                torch.cuda.empty_cache()
                emb.model.to("cpu")
                emb.device = "cpu"
                use_cuda = False
                print("  [emb] CUDA OOM, fallback to CPU", flush=True)
                arr = emb.encode(batch)
            else:
                raise
        outs.append(np.asarray(arr, dtype=np.float32))
        if use_cuda:
            torch.cuda.empty_cache()
    return np.concatenate(outs, axis=0) if outs else np.zeros((0, 1024), np.float32)


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset.json"))
    ap.add_argument("--raw", default=str(EHR_CACHE / "raw.jsonl"))
    ap.add_argument("--keywords", default=str(EHR_CACHE / "keywords.json"))
    ap.add_argument("--out", default="", help="Output JSON path (default includes dataset identity)")
    ap.add_argument("--ids-file", default="")
    add_dataset_args(ap)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--top-k", type=int, default=0, help="0=用 QueryParam 默认 60")
    ap.add_argument("--emb-batch", type=int, default=16)
    ap.add_argument("--binary-edges", action="store_true", help="只用 arity==2 的普通图边")
    args = ap.parse_args()

    from common.embedder import Embedder

    qlist = json.loads((ROOT / args.subset).read_text(encoding="utf-8"))
    validate_dataset_size(args, len(qlist), "questions")
    qs = {q["id"]: q for q in qlist}
    ids = [q["id"] for q in qlist]
    if args.ids_file:
        ids = [r["id"] for r in json.loads((ROOT / args.ids_file).read_text(encoding="utf-8"))]
    if args.limit:
        ids = ids[: args.limit]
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
    print(f"questions {len(ids)}; raw chunks found {len(raw)}/{len(need_chunks)}", flush=True)

    t0 = time.time()
    graphs = {}
    ent_texts, rel_texts = [], []
    ent_index, rel_index = {}, {}
    for qid in ids:
        q = qs[qid]
        rows = [raw[c] for c in q["chunks"] if c in raw]
        g = build_graph(rows, summarize=None, enc=None, log=lambda *a: None)
        if args.binary_edges:
            g["hyperedges"] = [e for e in g["hyperedges"]
                               if len(set(e.get("members") or [])) == 2]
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
    print(f"graphs built in {time.time()-t0:.1f}s; unique ent texts {len(ent_texts)} / rel texts {len(rel_texts)}", flush=True)

    emb = Embedder(device=args.device, batch_size=args.emb_batch)
    t1 = time.time()
    print("encoding entity VDB texts ...", flush=True)
    ent_mat = encode_chunked(emb, ent_texts) if ent_texts else np.zeros((0, 1024), np.float32)
    ent_mat = ent_mat / np.clip(np.linalg.norm(ent_mat, axis=1, keepdims=True), 1e-9, None)
    print(f"  done {time.time()-t1:.1f}s", flush=True)
    t2 = time.time()
    print("encoding relation VDB texts ...", flush=True)
    rel_mat = encode_chunked(emb, rel_texts) if rel_texts else np.zeros((0, 1024), np.float32)
    rel_mat = rel_mat / np.clip(np.linalg.norm(rel_mat, axis=1, keepdims=True), 1e-9, None)
    print(f"  done {time.time()-t2:.1f}s", flush=True)

    qparam = QueryParam(mode="hyper", only_need_context=True, return_type="json")
    if args.top_k:
        qparam.top_k = args.top_k

    out, stats = [], []
    structs = {}
    for qi, qid in enumerate(ids, 1):
        q = qs[qid]
        g = graphs[qid]
        names = list(g["vertices"])
        edges = g["hyperedges"]
        ent_items = [{"entity_name": n, "__id__": "ent-" + n} for n in names]
        rel_items = []
        rel_row_idx = []
        for i, e in enumerate(edges):
            key = tuple(sorted(set(e.get("members") or [])))
            rel_items.append({"id_set": key, "__id__": "rel-" + str(i)})
            rel_txt = (e.get("keywords") or "") + str(key) + (e.get("description") or "")
            rel_row_idx.append(rel_index[rel_txt])
        ent_row_idx = [ent_index[str(n) + (g["vertices"][n].get("description") or "")]
                       for n in names]
        ent_rows = np.stack([ent_mat[i] for i in ent_row_idx]) if ent_row_idx else np.zeros((0, 1024), np.float32)
        rel_rows = np.stack([rel_mat[i] for i in rel_row_idx]) if rel_row_idx else np.zeros((0, 1024), np.float32)
        graph = SimpleHypergraph(g)
        chunks_db = SimpleChunks(q["chunks"])
        ent_vdb = SimpleVDB(ent_items, ent_rows, emb, "entity")
        rel_vdb = SimpleVDB(rel_items, rel_rows, emb, "relation")

        kw = kws.get(qid) or {}
        ll = ", ".join(kw.get("ll") or []) or q["question"]
        hl = ", ".join(kw.get("hl") or []) or q["question"]
        ent_ctx = await _build_entity_query_context(ll, graph, ent_vdb, chunks_db, qparam)
        rel_ctx = await _build_relation_query_context(hl, graph, ent_vdb, rel_vdb, chunks_db, qparam)
        context = combine_contexts(rel_ctx.get("context") if rel_ctx else None,
                                   ent_ctx.get("context") if ent_ctx else None)
        chunks = {"__ctx__": {"text": context, "section": "hyperrag_builder",
                              "note": "hyperrag_builder"}}
        out.append(dict(id=qid, patient_id=q.get("patient_id"), question=q["question"],
                        choices=q["choices"], answer=q["answer"],
                        category=q.get("category"), num_notes=q.get("num_notes"),
                        chunks=chunks))
        ents = (ent_ctx or {}).get("entities", [])
        rels = (ent_ctx or {}).get("hyperedges", []) + (rel_ctx or {}).get("hyperedges", [])
        srcs = (ent_ctx or {}).get("text_units", []) + (rel_ctx or {}).get("text_units", [])
        stats.append((len(context), len(ents), len(rels), len(srcs)))
        # 保存与 hyper_query contextJson 等价的结构化结果，供后续预算裁剪复用
        def _dedupe(items, key_fn):
            seen, res = set(), []
            for it in items:
                k = key_fn(it)
                if k in seen:
                    continue
                seen.add(k); res.append(it)
            return res
        e_all = _dedupe(((ent_ctx or {}).get("entities", []) + (rel_ctx or {}).get("entities", [])),
                        lambda x: x.get("entity_name"))
        h_all = _dedupe(((ent_ctx or {}).get("hyperedges", []) + (rel_ctx or {}).get("hyperedges", [])),
                        lambda x: tuple(sorted(x.get("entity_set") or [])))
        t_all = _dedupe(((ent_ctx or {}).get("text_units", []) + (rel_ctx or {}).get("text_units", [])),
                        lambda x: x.get("content"))
        for x in e_all: x["_layers"] = ["patient"]
        for x in h_all: x["_layers"] = ["patient"]
        for x in t_all: x["_layer"] = "patient"; x["_layers"] = ["patient"]
        structs[qid] = {"entities": e_all, "hyperedges": h_all, "text_units": t_all}
        print(f"  [{qi}/{len(ids)}] {qid} ctx={len(context)} ent={len(ents)} rel={len(rels)} src={len(srcs)}",
              flush=True)

    p = resolve(args.out) if args.out else output_file(OUTPUT_ROOT / "ehrnoteqa", args, "ret_hyperrag_builder")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {p}（{len(out)} 题）", flush=True)
    print(f"平均字符 {np.mean([s[0] for s in stats]):.0f} 实体 {np.mean([s[1] for s in stats]):.1f} "
          f"边 {np.mean([s[2] for s in stats]):.1f} 源 {np.mean([s[3] for s in stats]):.1f}", flush=True)
    sp = p.with_suffix(".stats.json")
    sp.write_text(json.dumps([dict(id=qid, chars=s[0], n_ent=s[1], n_rel=s[2], n_src=s[3])
                              for qid, s in zip(ids, stats)], ensure_ascii=False, indent=1),
                  encoding="utf-8")
    stp = p.with_suffix(".struct.json")
    stp.write_text(json.dumps(structs, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写结构化结果 {stp}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
