"""Three-layer path-scorer retrieval and delivery.

Pipeline:
  1. Start from the candidate structure produced by ``three_layer/retrieve.py``.
  2. Enumerate seed -> hyperedge -> member -> hyperedge paths per retrieval unit.
  3. Score path triplets with the trained MLP scorer and aggregate edge scores.
  4. Select hyperedges and entities and render the per-unit context.

Delivery caps per retrieval unit: at most 10 hyperedges and 10 entities,
description tokens <= 3200, source tokens <= 3200.  Layered mode applies the
caps independently to patient, guideline and UMLS layers; flat mode applies
one set of caps to the unified pool.
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openai import AsyncOpenAI  # noqa: E402
from config import OUTPUT_ROOT, MODEL_ROOT, LLM_BASE_URL, LLM_MODEL  # noqa: E402
from common.run_spec import add_dataset_args, dataset_dir, output_file, validate_dataset_size  # noqa: E402
from common.struct_features import make_features  # noqa: E402
from common.scoring import (  # noqa: E402
    MLP, edge_text, edge_members, link_topics, primary_layer,
    layer_of_layers, build_embedding_cache, mean_robust,
)
from three_layer import core as v2  # noqa: E402
from three_layer import budget as bmod  # noqa: E402
from three_layer import retrieve as nq  # noqa: E402
from three_layer import answer_judge as am  # noqa: E402
from three_layer import coverage as covmod  # noqa: E402

RAW = OUTPUT_ROOT / "three_layer" / "raw_results.json"
OUT_ROOT = OUTPUT_ROOT / "three_layer" / "path_scorer"
MODES = nq.MODES
LAYERS = ["patient", "guideline", "umls"]
SCORERS = {
    "dde": {"ckpt": "model_medical_cross_sh.pt", "struct": "dde"},
}


def unit_layers(mode: str):
    return LAYERS if mode.endswith("_layered") else ["__all__"]


def edge_layer_desc(e, layer):
    ld = e.get("_layer_descriptions") or {}
    lk = e.get("_layer_keywords") or {}
    desc = str(ld.get(layer) or e.get("description") or "")
    kw = str(lk.get(layer) or e.get("keywords") or "")
    return desc[:500], kw[:300]


def text_unit_layer(t):
    ls = t.get("_layers") or ([t.get("_layer")] if t.get("_layer") else [])
    return layer_of_layers(ls)


def select_sources(text_units, enc, max_tokens):
    out, total = [], 0
    for t in text_units:
        txt = str(t.get("content") or "")
        if not txt:
            continue
        nt = len(enc.encode(txt))
        if out and total + nt > max_tokens:
            break
        out.append(copy.deepcopy(t))
        total += nt
        if total >= max_tokens:
            break
    return out


def score_unit(q, edges, entities, seed_names, variant, ckpt, struct_kind,
               name_vecs, edge_vecs, qv, question_text, qwords, enc,
               max_edges, max_ent, max_rel_tok, scorer_topn):
    """Enumerate paths on candidate edges, score them and return selected edges/entities."""
    ents_map = {str(e.get("entity_name")): e for e in entities}
    stats = {"n_cand_edges": len(edges), "n_paths": 0, "n_scored_edges": 0,
             "n_topics": 0, "selected_edges": 0}
    if not edges:
        sel_ents = []
        for e in entities:
            if len(sel_ents) >= max_ent:
                break
            sel_ents.append(copy.deepcopy(e))
        stats["selected_edges"] = 0
        return [], sel_ents, stats

    cand_edges = []
    seen_keys = set()
    for e in edges:
        # Keep at most 8 members per hyperedge to bound path-triplet construction.
        members = edge_members(e, 8)
        if len(members) < 2:
            continue
        key = tuple(sorted(set(members)))
        if key in seen_keys:
            continue
        seen_keys.add(key)
        layer = layer_of_layers(e.get("_layers") or [])
        desc_disp, kw_disp = edge_layer_desc(e, layer)
        cand_edges.append({
            "entity_set": members,
            "description": e.get("description") or "",
            "keywords": e.get("keywords") or "",
            "weight": float(e.get("weight") or 0),
            "rank": e.get("rank", 0),
            "_layers": list(e.get("_layers") or []),
            "_layer_descriptions": e.get("_layer_descriptions"),
            "_layer_keywords": e.get("_layer_keywords"),
            "_orig": e,
            "key": key,
            "desc_disp": desc_disp,
            "kw_disp": kw_disp,
        })
    if not cand_edges:
        sel_ents = [copy.deepcopy(e) for e in entities[:max_ent]]
        return [], sel_ents, stats

    seed_names = [str(x) for x in seed_names if str(x)]
    seed_set = set(seed_names)
    adj = defaultdict(list)
    for ei, e in enumerate(cand_edges):
        for m in e["entity_set"]:
            adj[m].append(ei)

    paths = []
    for s in seed_names:
        for e1 in adj.get(s, []):
            paths.append((e1,))
            for m in cand_edges[e1]["entity_set"]:
                for e2 in adj.get(m, []):
                    if e2 != e1:
                        paths.append((e1, e2))
    paths = list(dict.fromkeys(paths))
    covered = {e for p in paths for e in p}
    for ei in range(len(cand_edges)):
        if ei not in covered:
            paths.append((ei,))
    stats["n_paths"] = len(paths)

    edge_vec = {}
    for ei, e in enumerate(cand_edges):
        et = ((e["keywords"] or "") + ". " + (e["description"] or "")).strip()
        ev = edge_vecs.get(et)
        if ev is None:
            ev = edge_vecs.get(edge_text(e["_orig"]))
        if ev is None:
            ev = np.zeros(next(iter(edge_vecs.values())).shape[0], dtype=np.float32)
        edge_vec[ei] = ev

    esim = {ei: float(edge_vec[ei] @ qv) for ei in range(len(cand_edges))}
    pscore_base = {p: float(np.mean([esim[e] for e in p])) - 0.02 * (len(p) - 1)
                   for p in paths}
    top_paths = sorted(pscore_base.items(), key=lambda x: -x[1])[:scorer_topn]

    tri_set = set()
    MAX_TRIPLES = 8000
    for p, _ in top_paths:
        if len(tri_set) >= MAX_TRIPLES:
            break
        if len(p) == 1:
            ei = p[0]
            ms = cand_edges[ei]["entity_set"]
            for s in ms:
                if s not in seed_set:
                    continue
                for m in ms:
                    if m != s:
                        tri_set.add((s, f"<hyperedge>{ei}", m))
                if len(tri_set) >= MAX_TRIPLES:
                    break
        else:
            e1, e2 = p
            m2 = set(cand_edges[e2]["entity_set"])
            shared = [m for m in cand_edges[e1]["entity_set"] if m in m2]
            for s in cand_edges[e1]["entity_set"]:
                if s not in seed_set:
                    continue
                for m in shared:
                    if m == s:
                        continue
                    tri_set.add((s, f"<hyperedge>{e1}", m))
                    for t in cand_edges[e2]["entity_set"]:
                        if t != m:
                            tri_set.add((m, f"<hyperedge>{e2}", t))
                    if len(tri_set) >= MAX_TRIPLES:
                        break
                if len(tri_set) >= MAX_TRIPLES:
                    break
    tri = sorted(tri_set)
    cand_names = sorted({x for tr in tri for x in (tr[0], tr[2])} | set(seed_names))
    topics = link_topics(cand_names, question_text, qwords)
    stats["n_topics"] = len(topics)

    esc = defaultdict(float)
    if tri:
        feats, edge_of = [], []
        dde = make_features(tri, topics, "dde")
        for h, rel, t in tri:
            if h not in dde or t not in dde:
                continue
            ei = int(rel.split("<hyperedge>")[1])
            feats.append(np.concatenate([qv, name_vecs[h], edge_vec[ei], name_vecs[t],
                                         dde[h], dde[t]]))
            edge_of.append(ei)
        if feats:
            X = np.stack(feats).astype(np.float32)
            if X.shape[1] != ckpt["dim"]:
                raise RuntimeError(f"feature dim {X.shape[1]} != ckpt dim {ckpt['dim']}")
            vals = []
            with torch.no_grad():
                for i in range(0, len(X), 1024):
                    vals.extend(torch.sigmoid(ckpt["model"](
                        torch.tensor(X[i:i + 1024], dtype=torch.float32))).numpy().tolist())
            for ei, val in zip(edge_of, vals):
                if val > esc[ei]:
                    esc[ei] = float(val)
            del feats, X, vals
    stats["n_scored_edges"] = sum(1 for i in range(len(cand_edges)) if esc[i] > 0.0)

    pscore = {p: float(np.mean([esc.get(e, 0.0) for e in p])) for p in paths}
    ranked = sorted(pscore.items(), key=lambda x: -x[1])

    sel_edges = []
    sel_keys = set()
    rel_tok = 0
    for p, _ in ranked:
        for ei in p:
            if len(sel_edges) >= max_edges:
                break
            e = cand_edges[ei]
            if e["key"] in sel_keys:
                continue
            nt = len(enc.encode(e["desc_disp"]))
            if sel_edges and rel_tok + nt > max_rel_tok:
                continue
            sel_keys.add(e["key"])
            sel_edges.append((ei, e))
            rel_tok += nt
        if len(sel_edges) >= max_edges:
            break
    if not sel_edges:
        for ei in range(min(len(cand_edges), max_edges)):
            sel_edges.append((ei, cand_edges[ei]))

    ent_score = defaultdict(lambda: -1.0)
    for p, ps in pscore.items():
        for ei in p:
            for m in cand_edges[ei]["entity_set"]:
                if ps > ent_score[m]:
                    ent_score[m] = ps

    all_names = []
    for _, e in sel_edges:
        for m in e["entity_set"]:
            if m not in all_names:
                all_names.append(m)
    for n in seed_names:
        if n not in all_names:
            all_names.append(n)
    orig_pos = {n: i for i, n in enumerate(all_names)}
    all_names.sort(key=lambda n: (-ent_score[n], orig_pos[n]))
    sel_entities = []
    for n in all_names:
        if len(sel_entities) >= max_ent:
            break
        if n in ents_map:
            e2 = copy.deepcopy(ents_map[n])
            e2["_entity_scorer_score"] = round(float(ent_score[n]), 6)
            sel_entities.append(e2)

    sel_edge_dicts = []
    for ei, e in sel_edges:
        out = copy.deepcopy(e["_orig"])
        out["_scorer_score"] = round(float(esc.get(ei, 0.0)), 6)
        out["_scorer_variant"] = variant
        sel_edge_dicts.append(out)
    stats["selected_edges"] = len(sel_edge_dicts)
    return sel_edge_dicts, sel_entities, stats


def select_struct(qid, q, entry, mode, variant, ckpt, struct_kind,
                  name_vecs, edge_vecs, qvec, enc, scorer_topn,
                  max_edges=10, max_ent=10, max_src_tok=3200, max_rel_tok=3200):
    struct = entry["structured"]
    all_edges = struct.get("hyperedges", []) or []
    all_entities = struct.get("entities", []) or []
    all_texts = struct.get("text_units", []) or []
    kw = entry.get("keywords") or {}
    ll = kw.get("low_level_keywords") or kw.get("ll") or []
    question_text = (q["question"] + " " + ", ".join(str(x) for x in ll)).lower()
    qwords = set(__import__("re").findall(r"[a-z]+", question_text))

    out = {"entities": [], "hyperedges": [], "text_units": []}
    stats = {"by_layer": {}}
    is_layered = mode.endswith("_layered")
    is_graph = mode.startswith("graph_")

    if is_layered:
        for layer in LAYERS:
            edges = [e for e in all_edges if layer_of_layers(e.get("_layers") or []) == layer]
            ents = [e for e in all_entities
                    if layer_of_layers(e.get("_layers") or (["umls"] if str(e.get("entity_name", "")).startswith("UMLS:") else [])) == layer]
            texts = [t for t in all_texts if text_unit_layer(t) == layer]
            if layer == "umls" or not edges:
                sel_edges = []
                sel_ents = [copy.deepcopy(e) for e in ents[:max_ent]]
                st = {"n_cand_edges": len(edges), "n_paths": 0, "n_scored_edges": 0,
                      "n_topics": 0, "selected_edges": 0}
            else:
                seeds = [str(e.get("entity_name")) for e in ents[:60]]
                if is_graph and len(seeds) < 20:
                    seen = set(seeds)
                    for e in edges:
                        for m in edge_members(e, 64):
                            if m not in seen:
                                seen.add(m); seeds.append(m)
                            if len(seeds) >= 60:
                                break
                        if len(seeds) >= 60:
                            break
                sel_edges, sel_ents, st = score_unit(
                    q, edges, ents, seeds, variant, ckpt, struct_kind,
                    name_vecs, edge_vecs, qvec, question_text, qwords, enc,
                    max_edges, max_ent, max_rel_tok, scorer_topn)
            sel_texts = select_sources(texts, enc, max_src_tok)
            out["entities"].extend(sel_ents)
            out["hyperedges"].extend(sel_edges)
            out["text_units"].extend(sel_texts)
            stats["by_layer"][layer] = {
                **st,
                "selected_entities": len(sel_ents),
                "selected_sources": len(sel_texts),
                "source_tokens": sum(len(enc.encode(str(t.get("content") or ""))) for t in sel_texts),
                "relation_tokens": sum(len(enc.encode(edge_layer_desc(e, layer_of_layers(e.get("_layers") or []))[0]))
                                       for e in sel_edges),
            }
    else:
        seeds = [str(e.get("entity_name")) for e in all_entities[:60]]
        if is_graph and len(seeds) < 20:
            seen = set(seeds)
            for e in all_edges:
                for m in edge_members(e, 64):
                    if m not in seen:
                        seen.add(m); seeds.append(m)
                    if len(seeds) >= 60:
                        break
                if len(seeds) >= 60:
                    break
        sel_edges, sel_ents, st = score_unit(
            q, all_edges, all_entities, seeds, variant, ckpt, struct_kind,
            name_vecs, edge_vecs, qvec, question_text, qwords, enc,
            max_edges, max_ent, max_rel_tok, scorer_topn)
        sel_texts = select_sources(all_texts, enc, max_src_tok)
        out["entities"] = sel_ents
        out["hyperedges"] = sel_edges
        out["text_units"] = sel_texts
        stats["by_layer"]["__all__"] = {
            **st,
            "selected_entities": len(sel_ents),
            "selected_sources": len(sel_texts),
            "source_tokens": sum(len(enc.encode(str(t.get("content") or ""))) for t in sel_texts),
            "relation_tokens": sum(len(enc.encode(edge_layer_desc(e, layer_of_layers(e.get("_layers") or []))[0]))
                                   for e in sel_edges),
        }
    return out, stats


def build_context(sel_struct, layer_notes):
    ctx, inc = bmod.format_budget(
        sel_struct, total_budget=10**9, layer_budgets=None,
        layer_notes=layer_notes, max_entities_per_layer=10, max_edges_per_layer=10)
    return ctx, inc


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=sorted(SCORERS), default="dde")
    ap.add_argument("--raw", default=str(RAW))
    ap.add_argument("--questions", default="", help="Question JSON file (default: configured three-layer questions)")
    ap.add_argument("--out-root", default=str(OUT_ROOT))
    add_dataset_args(ap)
    ap.add_argument("--scorer", default="")
    ap.add_argument("--scorer-dir", default=str(MODEL_ROOT))
    ap.add_argument("--struct", default="")
    ap.add_argument("--scorer-topn", type=int, default=200)
    ap.add_argument("--max-entities", type=int, default=10)
    ap.add_argument("--max-hyperedges", type=int, default=10)
    ap.add_argument("--max-source-tokens", type=int, default=3200)
    ap.add_argument("--max-relation-tokens", type=int, default=3200)
    ap.add_argument("--answer", action="store_true")
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--tag", default="qwen3.8_27b")
    ap.add_argument("--judge-base-url", default="")
    ap.add_argument("--judge-model", default=LLM_MODEL)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--stage", choices=["answer", "judge", "both"], default="both")
    ap.add_argument("--no-disable-thinking", action="store_true")
    args = ap.parse_args()

    import tiktoken
    enc = tiktoken.encoding_for_model("gpt-4o")

    raw = json.loads(Path(args.raw).read_text(encoding="utf-8"))
    out_root = Path(args.out_root); out_root.mkdir(parents=True, exist_ok=True)
    out_dir = dataset_dir(out_root, args); out_dir.mkdir(parents=True, exist_ok=True)
    cfg = SCORERS[args.variant]
    ckpt_path = Path(args.scorer) if args.scorer else Path(args.scorer_dir) / cfg["ckpt"]
    struct_kind = args.struct or cfg["struct"]

    t0 = time.time()
    name_vecs, edge_vecs = build_embedding_cache(raw, out_dir, MODES)
    model = v2.get_model()
    questions = {q["id"]: q for q in nq.load_new_questions(args.questions or None)}
    validate_dataset_size(args, len(raw), "questions in raw results")
    if len(questions) != args.dataset_size:
        raise SystemExit(f"dataset size mismatch: --dataset-size={args.dataset_size}, "
                         f"but question file contains {len(questions)} questions")
    qids = sorted(raw.keys())
    qvecs = {qid: model.encode([questions[qid]["question"]], convert_to_numpy=True,
                               normalize_embeddings=True, show_progress_bar=False)[0].astype(np.float32)
             for qid in qids}
    ck = torch.load(ckpt_path, map_location="cpu")
    smodel = MLP(ck["dim"])
    smodel.load_state_dict(ck["state"]); smodel.eval()
    ckpt = {"dim": ck["dim"], "model": smodel}
    print(f"[path-scorer:{args.variant}] loaded {ckpt_path} dim={ck['dim']} struct={struct_kind}", flush=True)

    out_raw = {}
    all_stats = {}
    contexts = {}
    per_question = {}
    for qi, qid in enumerate(qids, 1):
        q = questions[qid]
        entry = copy.deepcopy(raw[qid])
        out_raw[qid] = {"patient_id": entry.get("patient_id"), "question": entry.get("question"),
                        "keywords": entry.get("keywords")}
        all_stats[qid] = {}
        per_question[qid] = {}
        contexts[qid] = {}
        for mode in MODES:
            sel_struct, st = select_struct(
                qid, q, entry[mode], mode, args.variant, ckpt, struct_kind,
                name_vecs, edge_vecs, qvecs[qid], enc, args.scorer_topn,
                args.max_hyperedges, args.max_entities,
                args.max_source_tokens, args.max_relation_tokens)
            e2 = copy.deepcopy(entry[mode])
            e2["structured"] = sel_struct
            e2["layer_notes"] = entry[mode].get("layer_notes")
            for k in ("seed_entities", "linked_guideline_entities", "umls_cuis"):
                if k in entry[mode]:
                    e2[k] = entry[mode][k]
            out_raw[qid][mode] = e2
            all_stats[qid][mode] = st
            ctx, inc = build_context(sel_struct, entry[mode].get("layer_notes"))
            cov = covmod.coverage(q, inc)
            contexts[qid][mode] = ctx
            per_question[qid][mode] = {
                "layer_coverage": cov,
                "context_chars": len(ctx),
                "n_entities": len(inc.get("entities", [])),
                "n_hyperedges": len(inc.get("hyperedges", [])),
                "n_text_units": len(inc.get("text_units", [])),
                "high_order_edges": sum(1 for e in inc.get("hyperedges", [])
                                        if len(e.get("entity_set") or []) >= 3),
            }
        if qi % 8 == 0 or qi == len(qids):
            print(f"[path-scorer:{args.variant}] {qi}/{len(qids)} {time.time()-t0:.1f}s", flush=True)

    output_file(out_root, args, "raw_results_path", args.variant).write_text(
        json.dumps(out_raw, ensure_ascii=False, indent=1), encoding="utf-8")
    output_file(out_root, args, "contexts", args.variant).write_text(
        json.dumps(contexts, ensure_ascii=False, indent=1), encoding="utf-8")

    rep = {mode: mean_robust(per_question, mode, qids) for mode in MODES}
    # 补充交付字段数量均值
    for mode in MODES:
        rep[mode]["n_entities"] = round(sum(per_question[q][mode]["n_entities"] for q in qids) / len(qids), 1)
        rep[mode]["n_hyperedges"] = round(sum(per_question[q][mode]["n_hyperedges"] for q in qids) / len(qids), 1)
        rep[mode]["n_text_units"] = round(sum(per_question[q][mode]["n_text_units"] for q in qids) / len(qids), 1)
    out = {
        "variant": args.variant, "ckpt": str(ckpt_path), "struct": struct_kind,
        "setting": "path_two_route_token_caps_10_10", "report": rep,
        "per_question": per_question,
        "scorer_stats": {
            "mean_paths": {m: round(sum(all_stats[q][m]["by_layer"].get(
                LAYERS[0] if m.endswith("_layered") else "__all__", {}).get("n_paths", 0)
                for q in qids) / len(qids), 1) for m in MODES},
            "mean_cand_edges": {m: round(sum(sum(v.get("n_cand_edges", 0) for v in all_stats[q][m]["by_layer"].values())
                                           for q in qids) / len(qids), 1) for m in MODES},
            "mean_scored_edges": {m: round(sum(sum(v.get("n_scored_edges", 0) for v in all_stats[q][m]["by_layer"].values())
                                              for q in qids) / len(qids), 1) for m in MODES},
        },
        "layer_stats": all_stats,
    }
    output_file(out_root, args, "summary_retrieval", args.variant).write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    slug = f"{args.dataset_name}_{args.dataset_size}"
    lines = [f"# Path-scorer retrieval summary ({args.variant}, {slug})", "",
             f"Per-unit caps: sources <= {args.max_source_tokens} tokens, "
             f"hyperedges <= {args.max_hyperedges} and description <= {args.max_relation_tokens} tokens, "
             f"entities <= {args.max_entities}.", "",
             "| mode | P | G | U(applicable) | joint_full | joint_mean | ctx_chars | ent | edge | src | high_order_edges |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        r = rep[mode]
        u = "NA" if r["umls"] is None else f"{r['umls']:.3f}(n={r['umls_n']})"
        lines.append(f"| {mode} | {r['patient']:.3f} | {r['guideline']:.3f} | {u} | "
                     f"{r['joint_full']}/{len(qids)} | {r['joint_mean']:.3f} | "
                     f"{int(r['context_chars'])} | {r['n_entities']} | {r['n_hyperedges']} | "
                     f"{r['n_text_units']} | {r['high_order_edges']} |")
    lines.append("")
    lines.append(f"- mean paths: {out['scorer_stats']['mean_paths']}")
    lines.append(f"- mean candidate edges: {out['scorer_stats']['mean_cand_edges']}")
    lines.append(f"- mean scored edges: {out['scorer_stats']['mean_scored_edges']}")
    output_file(out_root, args, "summary_retrieval", args.variant, ext=".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)

    if args.answer:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        act_client = AsyncOpenAI(api_key="no-need", base_url=args.base_url, timeout=600)
        judge_client = AsyncOpenAI(api_key="no-need", base_url=args.judge_base_url or args.base_url, timeout=600)
        disable_thinking = not args.no_disable_thinking
        sem = asyncio.Semaphore(args.workers)
        ans_path = output_file(out_root, args, "answers", f"{args.tag}_{args.variant}")
        answers = json.loads(ans_path.read_text(encoding="utf-8")) if ans_path.exists() else {}

        todo_a = [(qid, m) for qid in qids for m in modes
                  if not answers.get(qid, {}).get(m, {}).get("answer")]
        print(f"[answer:{args.variant}:path] todo={len(todo_a)} model={args.model}", flush=True)

        if args.stage in ("answer", "both"):
            async def do_answer(qid, mode):
                q = questions[qid]; ctx = contexts[qid][mode]
                prompt = (
                    "你是一名 CKM 临床助手。请只根据下面提供的检索证据回答问题，不要使用证据之外的知识；"
                    "如果证据不足请明确说明。请分点回答，保留关键数值、实体名和指南依据。\n\n"
                    f"【检索证据】\n{ctx}\n\n【问题】\n{q['question']}"
                )
                t0a = time.time()
                async with sem:
                    ans = await am.call_model(act_client, args.model, prompt, max_tokens=1500,
                                              disable_thinking=disable_thinking)
                answers.setdefault(qid, {})[mode] = {
                    "context_chars": len(ctx), "answer": ans,
                    "elapsed": round(time.time() - t0a, 1),
                }
                ans_path.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"[answer:{args.variant}:path:{args.tag}] {qid} {mode} len={len(ans)} "
                      f"{time.time()-t0a:.1f}s", flush=True)
            if args.workers <= 1:
                for qid, m in todo_a:
                    await do_answer(qid, m)
            else:
                await asyncio.gather(*[do_answer(qid, m) for qid, m in todo_a])
            print(f"[answer:{args.variant}:path] done", flush=True)

        if args.stage in ("judge", "both"):
            todo_j = [(qid, m) for qid in qids for m in modes
                      if answers.get(qid, {}).get(m, {}).get("answer")
                      and not answers.get(qid, {}).get(m, {}).get("judge")]
            print(f"[judge:{args.variant}:path] todo={len(todo_j)} model={args.judge_model}", flush=True)

            async def do_judge(qid, mode):
                q = questions[qid]
                ans = answers[qid][mode]["answer"]
                t0j = time.time()
                async with sem:
                    jd = await am.judge_answer(judge_client, args.judge_model, q, ans,
                                               disable_thinking=disable_thinking)
                answers[qid][mode]["judge"] = jd
                ans_path.write_text(json.dumps(answers, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"[judge:{args.variant}:path:{args.tag}] {qid} {mode}: {jd['verdict']} "
                      f"{jd['point_coverage']:.2f} {time.time()-t0j:.1f}s", flush=True)
            if args.workers <= 1:
                for qid, m in todo_j:
                    await do_judge(qid, m)
            else:
                await asyncio.gather(*[do_judge(qid, m) for qid, m in todo_j])
            print(f"[judge:{args.variant}:path] done", flush=True)

        report = {}
        for mode in modes:
            judged = [answers[q][mode]["judge"] for q in qids
                      if mode in answers.get(q, {}) and answers[q][mode].get("judge")]
            if judged:
                report[mode] = {
                    "n": len(judged),
                    "ans_cov": round(sum(j["point_coverage"] for j in judged) / len(judged), 3),
                    "verdicts": dict(Counter(j["verdict"] for j in judged)),
                }
        output_file(out_root, args, "answer_summary", f"{args.tag}_{args.variant}").write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        alines = [f"# Path-scorer answer/judge summary ({args.variant}, {slug})", "",
                  "| mode | n | ans_cov | verdicts |", "|---|---|---|---|"]
        for m in modes:
            if m in report:
                r = report[m]
                alines.append(f"| {m} | {r['n']} | {r['ans_cov']:.3f} | {r['verdicts']} |")
        output_file(out_root, args, "answer_summary", args.variant, ext=".md").write_text(
            "\n".join(alines) + "\n", encoding="utf-8")
        print("\n".join(alines), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
