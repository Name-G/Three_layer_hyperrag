"""Measure retrieval latency and build contexts for three-layer methods.

Methods:
  dense             : dense chunk/card retrieval, one unified retrieval unit
  graph_layered     : binary-edge graph retrieval per layer, no scorer
  hyper_layered     : two-route hypergraph retrieval per layer, no scorer
  hyper_layered_dde : hyper_layered plus path scoring with the DDE scorer

All no-scorer methods use the per-retrieval-unit caps:
  sources <= 3200 tokens, hyperedges <= 10 and description <= 3200 tokens,
  entities <= 10.  Layered methods have one unit per layer; dense has one
  unified unit.

Retrieval timing excludes model/index loading, keyword extraction LLM calls
and answer generation.  Dataset identity and method caps are CLI parameters.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import OUTPUT_ROOT, MODEL_ROOT, resolve  # noqa: E402
from common.run_spec import add_dataset_args, dataset_dir, output_file, dataset_slug, validate_dataset_size  # noqa: E402
from common.scoring import (  # noqa: E402
    MLP, layer_of_layers, edge_members, build_embedding_cache,
)
from common.struct_features import make_features  # noqa: E402,F401
from three_layer import core as v2  # noqa: E402
from three_layer import retrieve as nq  # noqa: E402
from three_layer import graph_baseline as gmod  # noqa: E402
from three_layer import path_scorer as ps  # noqa: E402

LAYERS = ["patient", "guideline", "umls"]


def qvec_norm(vec):
    v = np.asarray(vec, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-9)


def layer_edges(struct, layer):
    return [e for e in (struct.get("hyperedges") or [])
            if layer_of_layers(e.get("_layers") or []) == layer]


def layer_entities(struct, layer):
    return [e for e in (struct.get("entities") or [])
            if layer_of_layers(e.get("_layers") or
                               (["umls"] if str(e.get("entity_name", "")).startswith("UMLS:") else [])) == layer]


def layer_texts_by_primary(struct, layer):
    return [t for t in (struct.get("text_units") or [])
            if ps.text_unit_layer(t) == layer]


def select_nopath_second_budget(struct, layer_notes, enc,
                                max_entities=10, max_hyperedges=10,
                                max_source_tokens=3200, max_relation_tokens=3200):
    """Second budget without a scorer: keep original order, caps 10/10 + token limits."""
    out = {"entities": [], "hyperedges": [], "text_units": []}
    for layer in LAYERS:
        edges = layer_edges(struct, layer)
        ents = layer_entities(struct, layer)
        texts = layer_texts_by_primary(struct, layer)

        sel_ents = [copy.deepcopy(e) for e in ents[:max_entities]]
        sel_edges = []
        seen_keys = set()
        rel_tok = 0
        for e in edges:
            if len(sel_edges) >= max_hyperedges:
                break
            members = edge_members(e, 64)
            if len(members) < 2:
                continue
            key = tuple(sorted(set(members)))
            if key in seen_keys:
                continue
            desc_disp, kw_disp = ps.edge_layer_desc(e, layer)
            nt = len(enc.encode(desc_disp))
            if sel_edges and rel_tok + nt > max_relation_tokens:
                continue
            seen_keys.add(key)
            sel_edges.append(copy.deepcopy(e))
            rel_tok += nt
        sel_texts = ps.select_sources(texts, enc, max_source_tokens)

        out["entities"].extend(sel_ents)
        out["hyperedges"].extend(sel_edges)
        out["text_units"].extend(sel_texts)

    ctx, inc = ps.build_context(out, layer_notes)
    return ctx, inc


async def embed_corpus_sorted(texts, batch_size=64):
    """Length-sorted CPU encoding to reduce padding; preserves input order."""
    model = v2.get_model()
    n = len(texts)
    mat = np.zeros((n, 1024), dtype=np.float32)
    if n == 0:
        return mat
    order = sorted(range(n), key=lambda i: len(texts[i]))
    for start in range(0, n, batch_size):
        idxs = order[start:start + batch_size]
        batch = [texts[i] for i in idxs]
        vecs = model.encode(batch, batch_size=batch_size, convert_to_numpy=True,
                            prompt_name="document", show_progress_bar=False)
        mat[idxs] = np.asarray(vecs, dtype=np.float32)
    return mat


async def dense_prepare(questions, guide_comps, patient_data, links, cards, cache_path=None):
    """Precompute dense corpus embeddings outside the timed region."""
    card_texts, _, _, _ = v2.make_card_texts(cards, links)
    guide_texts = []
    for comp in guide_comps:
        for val in comp.text_chunks.values():
            content = val.get("content", "") if isinstance(val, dict) else str(val)
            if content:
                guide_texts.append(content)
    patient_texts = {}
    for pid, item in patient_data.items():
        arr = []
        for val in item["comp"].text_chunks.values():
            content = val.get("content", "") if isinstance(val, dict) else str(val)
            if content:
                arr.append(content)
        patient_texts[pid] = arr
    card_list = [card_texts[c] for c in sorted(card_texts)]

    # Embed unique texts once (same model / prompt as graph-side embedding calls).
    all_texts = []
    seen = set()
    def add_texts(xs):
        for x in xs:
            if x not in seen:
                seen.add(x); all_texts.append(x)
    add_texts(guide_texts)
    for pid in sorted(patient_texts):
        add_texts(patient_texts[pid])
    add_texts(card_list)
    t0 = time.time()
    mat = None
    if cache_path is not None and Path(cache_path).exists():
        try:
            z = np.load(cache_path, allow_pickle=True)
            if list(z["texts"]) == all_texts:
                mat = np.asarray(z["vecs"], dtype=np.float32)
                print(f"[dense] cache hit {len(all_texts)} texts", flush=True)
        except Exception as exc:
            print(f"[dense] cache ignored: {exc}", flush=True)
    if mat is None:
        print(f"[dense] encoding {len(all_texts)} corpus texts ...", flush=True)
        mat = await embed_corpus_sorted(all_texts)
        mat = np.asarray(mat, dtype=np.float32)
        if cache_path is not None:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, texts=np.array(all_texts, dtype=object), vecs=mat)
            print(f"[dense] saved cache {cache_path}", flush=True)
    mat /= np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9, None)
    text2idx = {t: i for i, t in enumerate(all_texts)}
    print(f"[dense] encoded in {time.time()-t0:.1f}s", flush=True)

    mats, texts_by_pid = {}, {}
    for pid in sorted(patient_texts):
        xs, seen_p = [], set()
        for x in patient_texts[pid] + guide_texts + card_list:
            if x not in seen_p:
                seen_p.add(x); xs.append(x)
        idxs = [text2idx[x] for x in xs]
        mats[pid] = mat[idxs]
        texts_by_pid[pid] = xs
    return mats, texts_by_pid


async def dense_retrieve_async(q, patient_id, dense_mats, dense_texts, dense_tokens, max_source_tokens):
    qv = qvec_norm((await v2.embed_texts([q["question"]]))[0])
    mat = dense_mats[patient_id]
    texts = dense_texts[patient_id]
    toks = dense_tokens[patient_id]
    sims = mat @ qv
    order = np.argsort(-sims)
    chosen, used = [], 0
    for idx in order:
        idx = int(idx)
        nt = toks[idx]
        if chosen and used + nt > max_source_tokens:
            break
        chosen.append(idx)
        used += nt
        if used >= max_source_tokens:
            break
    lines = [f"【层来源】Dense 向量检索（患者病历 + 指南 + UMLS 卡片；sources≤{max_source_tokens} token）"]
    for i, idx in enumerate(chosen, 1):
        lines.append(f"[Source {i}] {texts[idx]}")
    return "\n".join(lines)


async def hyper_layered_retrieve(q, kw, patient_pool, guide_pool, linker, links, cards,
                                 card_matrix, cui_to_row, rel_adj, param, item):
    ll_kw = kw.get("low_level_keywords") or kw.get("ll") or []
    hl_kw = kw.get("high_level_keywords") or kw.get("hl") or []
    ll_str = ", ".join(str(x) for x in ll_kw)
    hl_str = ", ".join(str(x) for x in hl_kw)
    seed = v2.match_seed_entities(ll_kw, patient_pool)
    q_vec = qvec_norm((await v2.embed_texts([q["question"]]))[0])
    p_h = await v2.retrieve_with_keywords(patient_pool, ll_str, hl_str, param)
    if not seed:
        seed = [e["entity_name"] for e in p_h.get("entities", [])[:15]]
    linker.inferred_cui = {}
    linked_guide = linker.link(seed)
    g_h = await v2.retrieve_with_keywords(guide_pool, ll_str, hl_str, param)
    if linked_guide:
        ls = set(linked_guide)
        g_h["entities"].sort(key=lambda e: 0 if e.get("entity_name") in ls else 1)
        g_h["hyperedges"].sort(key=lambda e: 0 if (ls & set(e.get("entity_set") or [])) else 1)
    umls_cuis = v2.select_umls_cards(
        g_h, links, cards, max_cards=8, inferred_cui=linker.inferred_cui,
        priority_names=seed + linked_guide, query_vec=q_vec,
        card_matrix=card_matrix, cui_to_row=cui_to_row, rel_adj=rel_adj)
    u_texts = [{"id": f"U{i}", "content": item["card_texts"][c], "_layer": "umls"}
               for i, c in enumerate(umls_cuis)]
    u_entities = [{"entity_name": f"UMLS:{c}", "entity_type": "UMLS_CONCEPT",
                   "description": item["card_texts"][c], "additional_properties": "",
                   "rank": 0, "_layers": ["umls"]} for c in umls_cuis]
    v2.annotate_struct(p_h, patient_pool)
    v2.annotate_struct(g_h, guide_pool)
    layered_h = v2.merge_structs([p_h, g_h, {"entities": u_entities,
                                             "hyperedges": [], "text_units": u_texts}])
    notes = f"患者层种子={seed[:8]} | 指南链接实体数={len(linked_guide)} | UMLS={umls_cuis}"
    return layered_h, notes, q_vec


async def graph_layered_retrieve(q, kw, patient_pool, guide_pool, linker, links, cards,
                                 card_matrix, cui_to_row, rel_adj, param, item):
    ll_kw = kw.get("low_level_keywords") or kw.get("ll") or []
    hl_kw = kw.get("high_level_keywords") or kw.get("hl") or []
    hl_str = ", ".join(str(x) for x in hl_kw)
    seed = v2.match_seed_entities(ll_kw, patient_pool)
    q_vec = qvec_norm((await v2.embed_texts([q["question"]]))[0])
    p_g = await gmod.retrieve_graph_mode(patient_pool, hl_str, param)
    if not seed:
        seed = [e["entity_name"] for e in p_g.get("entities", [])[:15]]
    linker.inferred_cui = {}
    linked_guide_g = linker.link(seed)
    g_g = await gmod.retrieve_graph_mode(guide_pool, hl_str, param)
    if linked_guide_g:
        ls = set(linked_guide_g)
        g_g["entities"].sort(key=lambda e: 0 if e.get("entity_name") in ls else 1)
        g_g["hyperedges"].sort(key=lambda e: 0 if (ls & set(e.get("entity_set") or [])) else 1)
    umls_g = v2.select_umls_cards(
        g_g, links, cards, max_cards=8, inferred_cui=linker.inferred_cui,
        priority_names=seed + linked_guide_g, query_vec=q_vec,
        card_matrix=card_matrix, cui_to_row=cui_to_row, rel_adj=rel_adj)
    gu_texts = [{"id": f"U{i}", "content": item["card_texts"][c], "_layer": "umls"}
                for i, c in enumerate(umls_g)]
    gu_entities = [{"entity_name": f"UMLS:{c}", "entity_type": "UMLS_CONCEPT",
                    "description": item["card_texts"][c], "additional_properties": "",
                    "rank": 0, "_layers": ["umls"]} for c in umls_g]
    v2.annotate_struct(p_g, patient_pool)
    v2.annotate_struct(g_g, guide_pool)
    layered_g = v2.merge_structs([p_g, g_g, {"entities": gu_entities,
                                             "hyperedges": [], "text_units": gu_texts}])
    notes = (f"普通图 graph模式 患者层种子={seed[:8]} | 指南链接实体数={len(linked_guide_g)} "
             f"| UMLS={umls_g}")
    return layered_g, notes, q_vec


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--keywords", default="", help="Keyword cache JSON; default uses dataset identity")
    ap.add_argument("--questions", default="", help="Question JSON file override")
    ap.add_argument("--out-dir", default="", help="Output root; dataset identity subdirectory is created")
    ap.add_argument("--scorer-dir", default=str(MODEL_ROOT))
    ap.add_argument("--scorers", default="dde", help="Comma-separated scorers; only dde is supported")
    ap.add_argument("--emb-cache", default="", help="Existing path-scorer embeddings NPZ")
    ap.add_argument("--raw-results", default="", help="Raw-result JSON used to build embedding caches")
    ap.add_argument("--scorer-topn", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--num-threads", type=int, default=4, help="CPU threads for stable timing")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-source-tokens", type=int, default=3200)
    ap.add_argument("--max-relation-tokens", type=int, default=3200)
    ap.add_argument("--max-entities", type=int, default=10)
    ap.add_argument("--max-hyperedges", type=int, default=10)
    add_dataset_args(ap)
    args = ap.parse_args()

    import tiktoken
    torch.set_num_threads(args.num_threads)
    enc_tok = tiktoken.encoding_for_model("gpt-4o")

    out_root = resolve(args.out_dir) if args.out_dir else OUTPUT_ROOT / "three_layer"
    out_dir = dataset_dir(out_root, args); out_dir.mkdir(parents=True, exist_ok=True)
    slug = dataset_slug(args)
    questions = nq.load_new_questions(args.questions or None)
    validate_dataset_size(args, len(questions), "questions")
    if args.limit:
        questions = questions[: args.limit]
    qmap = {q["id"]: q for q in questions}
    kw_path = resolve(args.keywords) if args.keywords else output_file(out_root, args, "keywords")
    keywords = json.loads(kw_path.read_text(encoding="utf-8"))
    raw_results_path = resolve(args.raw_results) if args.raw_results else output_file(out_root, args, "raw_results")

    links = json.loads((v2.PROCESSED / "umls_entity_links.json").read_text(encoding="utf-8"))
    cards = json.loads((v2.PROCESSED / "umls_concept_cards.json").read_text(encoding="utf-8"))
    card_texts, card_chunks, card_vertices, card_meta = v2.make_card_texts(cards, links)
    card_list = list(card_meta)
    card_cache = out_dir / f"card_matrix_{slug}.npz"
    if card_cache.exists():
        try:
            cz = np.load(card_cache, allow_pickle=True)
            if list(cz["cuis"]) == [m["cui"] for m in card_list]:
                card_matrix = np.asarray(cz["matrix"], dtype=np.float32)
                print(f"loaded card matrix cache {card_matrix.shape}", flush=True)
            else:
                card_matrix = None
        except Exception:
            card_matrix = None
    else:
        card_matrix = None
    if card_matrix is None:
        print(f"encoding card matrix ({len(card_list)} cards) ...", flush=True)
        card_matrix = await embed_corpus_sorted([card_texts[m["cui"]] for m in card_list])
        card_matrix = np.asarray(card_matrix, dtype=np.float32)
        np.savez_compressed(card_cache, cuis=np.array([m["cui"] for m in card_list], dtype=object),
                            matrix=card_matrix)
    card_matrix /= np.clip(np.linalg.norm(card_matrix, axis=1, keepdims=True), 1e-9, None)
    cui_to_row = {m["cui"]: i for i, m in enumerate(card_list)}
    rel_adj = v2.build_umls_relation_adj(cards)

    guide_dirs = sorted([d for d in v2.GUIDE_ROOT.iterdir()
                         if d.is_dir() and (d / "hypergraph_chunk_entity_relation.hgdb").exists()])
    guide_comps = [v2.DBComponents(d, "guideline") for d in guide_dirs]
    guide_pool = v2.UnifiedPool(guide_comps)
    linker = v2.GuideLinker(guide_pool, links)

    patient_data = {}
    for pid in sorted({q["patient_id"] for q in questions}):
        comp = v2.DBComponents(v2.PATIENT_DB_ROOT / pid, "patient")
        patient_data[pid] = {"comp": comp, "pool": v2.UnifiedPool([comp])}
    print(f"loaded guides={len(guide_comps)} patients={len(patient_data)} questions={len(questions)}", flush=True)

    # Dense corpus preparation
    dense_mats, dense_texts = await dense_prepare(
        questions, guide_comps, patient_data, links, cards, out_dir / "dense_embeddings.npz")
    dense_tokens = {pid: [len(enc_tok.encode(t)) for t in dense_texts[pid]] for pid in dense_texts}

    # Scorer loading (for hyper_layered + scorer methods)
    scorers = [s.strip() for s in args.scorers.split(",") if s.strip()]
    bad = [x for x in scorers if x != "dde"]
    if bad:
        raise SystemExit(f"unsupported scorer(s) in this project: {bad}")
    scorer_objs = {}
    name_vecs = edge_vecs = None
    if scorers:
        if args.emb_cache and resolve(args.emb_cache).exists():
            z = np.load(resolve(args.emb_cache), allow_pickle=True)
            name_vecs = {str(n): z["name_vecs"][i] for i, n in enumerate(z["names"])}
            edge_vecs = {str(t): z["edge_vecs"][i] for i, t in enumerate(z["edge_texts"])}
            print(f"loaded emb cache: {len(name_vecs)} names / {len(edge_vecs)} edges", flush=True)
        elif raw_results_path.exists():
            raw_for_emb = json.loads(raw_results_path.read_text(encoding="utf-8"))
            name_vecs, edge_vecs = build_embedding_cache(raw_for_emb, out_dir / "_emb", ps.MODES)
        else:
            raise SystemExit("--emb-cache or --raw-results is required for scorer variants")
        for variant in scorers:
            if variant not in ps.SCORERS:
                raise SystemExit(f"unknown scorer {variant}")
            cfg = ps.SCORERS[variant]
            ckpt_path = Path(args.scorer_dir) / cfg["ckpt"]
            ck = torch.load(ckpt_path, map_location="cpu")
            model = MLP(ck["dim"])
            model.load_state_dict(ck["state"]); model.eval()
            scorer_objs[variant] = {"ckpt": {"dim": ck["dim"], "model": model},
                                    "struct": cfg["struct"], "path": str(ckpt_path)}
            print(f"loaded scorer {variant} dim={ck['dim']} struct={cfg['struct']}", flush=True)

    param = v2.QueryParam(mode="hyper", only_need_context=False, return_type="json",
                          top_k=60, max_token_for_text_unit=1600,
                          max_token_for_entity_context=300, max_token_for_relation_context=1600)
    item = {"card_texts": card_texts}

    # Pre-pass for scorer variants: collect entity/edge names from live candidates and
    # encode any not present in the existing embedding cache (outside the timed region).
    if scorers:
        from common.scoring import edge_text as sc_edge_text
        need_names, need_edges = set(), set()
        for q in questions:
            kw = keywords.get(q["id"], {})
            struct, _, _ = await hyper_layered_retrieve(
                q, kw, patient_data[q["patient_id"]]["pool"], guide_pool, linker,
                links, cards, card_matrix, cui_to_row, rel_adj, param, item)
            for e in struct.get("hyperedges", []):
                for x in edge_members(e, 8):
                    need_names.add(str(x))
                et = ((e.get("keywords") or "") + ". " + (e.get("description") or "")).strip()
                need_edges.add(et)
                need_edges.add(sc_edge_text(e))
        miss_names = sorted(n for n in need_names if n not in name_vecs)
        miss_edges = sorted(t for t in need_edges if t not in edge_vecs)
        print(f"[prepass] missing names={len(miss_names)} missing edge texts={len(miss_edges)}", flush=True)
        if miss_names:
            mat = await embed_corpus_sorted(miss_names)
            mat /= np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9, None)
            for i, n in enumerate(miss_names):
                name_vecs[n] = mat[i]
        if miss_edges:
            mat = await embed_corpus_sorted(miss_edges)
            mat /= np.clip(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9, None)
            for i, t in enumerate(miss_edges):
                edge_vecs[t] = mat[i]

    # Build method runners
    async def run_dense(q):
        return await dense_retrieve_async(q, q["patient_id"], dense_mats, dense_texts,
                                          dense_tokens, args.max_source_tokens)

    async def run_hyper(q, kw):
        struct, notes, qvec = await hyper_layered_retrieve(
            q, kw, patient_data[q["patient_id"]]["pool"], guide_pool, linker, links, cards,
            card_matrix, cui_to_row, rel_adj, param, item)
        ctx, _ = select_nopath_second_budget(
            struct, notes, enc_tok, args.max_entities, args.max_hyperedges,
            args.max_source_tokens, args.max_relation_tokens)
        return ctx

    async def run_graph(q, kw):
        struct, notes, qvec = await graph_layered_retrieve(
            q, kw, patient_data[q["patient_id"]]["pool"], guide_pool, linker, links, cards,
            card_matrix, cui_to_row, rel_adj, param, item)
        ctx, _ = select_nopath_second_budget(
            struct, notes, enc_tok, args.max_entities, args.max_hyperedges,
            args.max_source_tokens, args.max_relation_tokens)
        return ctx

    async def run_hyper_scored(q, qid, kw, variant):
        struct, notes, qvec = await hyper_layered_retrieve(
            q, kw, patient_data[q["patient_id"]]["pool"], guide_pool, linker, links, cards,
            card_matrix, cui_to_row, rel_adj, param, item)
        so = scorer_objs[variant]
        entry = {"structured": struct, "keywords": kw}
        sel, _ = ps.select_struct(
            qid, q, entry, "hyper_layered", variant, so["ckpt"], so["struct"],
            name_vecs, edge_vecs, qvec, enc_tok, args.scorer_topn,
            args.max_hyperedges, args.max_entities,
            args.max_source_tokens, args.max_relation_tokens)
        ctx, _ = ps.build_context(sel, notes)
        return ctx

    method_names = ["dense", "graph_layered", "hyper_layered"] + [
        f"hyper_layered_{v}" for v in scorers]

    contexts = {q["id"]: {} for q in questions}
    timing = {}
    for mname in method_names:
        print(f"=== timing {mname} ===", flush=True)
        per_q = {}
        for qi, q in enumerate(questions, 1):
            qid = q["id"]
            kw = keywords.get(qid, {})
            samples = []
            first_ctx = None
            for rep in range(args.repeats + 1):
                t0 = time.perf_counter()
                if mname == "dense":
                    ctx = await run_dense(q)
                elif mname == "graph_layered":
                    ctx = await run_graph(q, kw)
                elif mname == "hyper_layered":
                    ctx = await run_hyper(q, kw)
                else:
                    variant = mname.split("hyper_layered_", 1)[1]
                    ctx = await run_hyper_scored(q, qid, kw, variant)
                dt = time.perf_counter() - t0
                if rep == 0:
                    first_ctx = ctx
                else:
                    samples.append(dt)
            contexts[qid][mname] = first_ctx
            per_q[qid] = {
                "median": float(statistics.median(samples)),
                "samples": [round(float(x), 6) for x in samples],
                "ctx_chars": len(first_ctx),
            }
            if qi % 8 == 0 or qi == len(questions):
                print(f"  [{mname}] {qi}/{len(questions)} median={per_q[qid]['median']:.3f}s "
                      f"ctx={len(first_ctx)}", flush=True)
        vals = [v["median"] for v in per_q.values()]
        timing[mname] = {
            "per_question": per_q,
            "summary": {
                "mean": round(float(statistics.mean(vals)), 6),
                "median": round(float(statistics.median(vals)), 6),
                "p95": round(float(np.percentile(vals, 95)), 6),
                "min": round(float(min(vals)), 6),
                "max": round(float(max(vals)), 6),
            },
        }

    output_file(out_root, args, "contexts").write_text(
        json.dumps(contexts, ensure_ascii=False, indent=1), encoding="utf-8")
    output_file(out_root, args, "timing").write_text(json.dumps({
        "meta": {
            "dataset_name": args.dataset_name,
            "dataset_size": args.dataset_size,
            "budget": "per retrieval unit: sources<=%d tokens, edges<=%d & desc<=%d tokens, entities<=%d"
                      % (args.max_source_tokens, args.max_hyperedges, args.max_relation_tokens, args.max_entities),
            "repeats": args.repeats,
            "note": "latency excludes index/model loading, keyword LLM extraction and answer generation",
        },
        "methods": timing,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    for mname, d in timing.items():
        print(f"SUMMARY {mname}: {d['summary']}", flush=True)
    print(f"written {out_dir}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
