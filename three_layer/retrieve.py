"""Three-layer retrieval over patient, guideline and UMLS pools.

Modes:
  hyper_layered : two-route hypergraph retrieval per layer with seed linking
  hyper_flat    : two-route hypergraph retrieval on the unified pool
  graph_layered : binary-edge graph retrieval per layer with seed linking
  graph_flat    : binary-edge graph retrieval on the unified pool

Dataset identity and question count are user-supplied.  Output files include
the dataset name and size in their names.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from hyperrag.base import QueryParam  # noqa: E402
from openai import AsyncOpenAI  # noqa: E402

from config import OUTPUT_ROOT, resolve  # noqa: E402
from common.run_spec import add_dataset_args, dataset_dir, output_file, validate_dataset_size  # noqa: E402
from three_layer import core as v2  # noqa: E402
from three_layer import budget as bmod  # noqa: E402
from three_layer import graph_baseline as gmod  # noqa: E402

NEWQ = v2.PROCESSED / "three_layer_questions_v2.json"
OUT_DIR = OUTPUT_ROOT / "three_layer" / "retrieval"
BUDGET_SETTING = "layer_14000_p4_g6_u4"
CFG = bmod.SETTINGS[BUDGET_SETTING]
MODES = ["hyper_layered", "hyper_flat", "graph_layered", "graph_flat"]


def load_new_questions(path=None):
    data = json.loads(Path(path or NEWQ).read_text(encoding="utf-8"))
    qs = []
    for pid in sorted(data):
        for q in data[pid]:
            qq = dict(q)
            qq["patient_id"] = pid
            patient_facts = []
            for x in q.get("patient_evidence_quotes") or []:
                if str(x).strip():
                    patient_facts.append({"name": str(x)[:40], "aliases": [str(x)]})
            for x in q.get("key_concepts") or []:
                if str(x).strip():
                    patient_facts.append({"name": str(x), "aliases": [str(x)]})
            guideline_facts = [{"name": str(x), "aliases": [str(x)]}
                               for x in (q.get("guideline_facts") or []) if str(x).strip()]
            umls_facts = [{"name": str(x), "aliases": [str(x)]}
                          for x in (q.get("umls_support") or []) if str(x).strip()]
            qq["layer_facts"] = {
                "patient": patient_facts[:10],
                "guideline": guideline_facts[:6],
                "umls": umls_facts[:4],
            }
            qs.append(qq)
    return qs


def layer_coverage_new(q, struct, pool=None):
    if pool is not None:
        v2.annotate_struct(struct, pool)
    texts = v2.layer_texts(struct)
    out = {}
    avail = []
    for layer in ("patient", "guideline", "umls"):
        facts = q["layer_facts"].get(layer) or []
        if not facts:
            out[layer] = {"coverage": None, "covered": [], "missing": [], "n": 0}
            continue
        flags = [v2.fact_in_text(f["aliases"], texts.get(layer, "")) for f in facts]
        out[layer] = {
            "coverage": sum(flags) / len(flags),
            "covered": [f["name"] for f, ok in zip(facts, flags) if ok],
            "missing": [f["name"] for f, ok in zip(facts, flags) if not ok],
            "n": len(flags),
        }
        avail.append(layer)
    out["joint_full"] = all(out[l]["coverage"] >= 1.0 for l in avail)
    out["joint_mean"] = sum(out[l]["coverage"] for l in avail) / max(len(avail), 1)
    out["umls_applicable"] = out["umls"]["coverage"] is not None
    return out


def mean_dict(per_question, mode):
    ss = [per_question[q][mode] for q in per_question]
    out = {}
    for k in ("patient", "guideline"):
        out[k] = round(sum(s["layer_coverage"][k]["coverage"] for s in ss) / len(ss), 3)
    uvals = [s["layer_coverage"]["umls"]["coverage"] for s in ss if s["layer_coverage"]["umls"]["coverage"] is not None]
    out["umls"] = round(sum(uvals) / len(uvals), 3) if uvals else None
    out["umls_n"] = len(uvals)
    out["joint_mean"] = round(sum(s["layer_coverage"]["joint_mean"] for s in ss) / len(ss), 3)
    out["joint_full"] = sum(1 for s in ss if s["layer_coverage"]["joint_full"])
    out["context_chars"] = round(sum(s["context_chars"] for s in ss) / len(ss), 0)
    return out


async def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="", help="Output root; dataset identity subdirectory is created")
    ap.add_argument("--reuse-keywords", default="")
    ap.add_argument("--questions", default="", help="Question JSON file override")
    ap.add_argument("--limit", type=int, default=0, help="0=all questions")
    ap.add_argument("--top-k", type=int, default=60)
    ap.add_argument("--max-token-for-text-unit", type=int, default=1600)
    ap.add_argument("--max-token-for-entity-context", type=int, default=300)
    ap.add_argument("--max-token-for-relation-context", type=int, default=1600)
    ap.add_argument("--max-cards", type=int, default=8)
    add_dataset_args(ap)
    args = ap.parse_args()
    out_root = resolve(args.out_dir) if args.out_dir else OUTPUT_ROOT / "three_layer"
    out_dir = dataset_dir(out_root, args); out_dir.mkdir(parents=True, exist_ok=True)
    questions = load_new_questions(args.questions or None)
    validate_dataset_size(args, len(questions), "questions")
    if args.limit:
        questions = questions[: args.limit]
    print(f"questions={len(questions)}", flush=True)
    links = json.loads((v2.PROCESSED / "umls_entity_links.json").read_text(encoding="utf-8"))
    cards = json.loads((v2.PROCESSED / "umls_concept_cards.json").read_text(encoding="utf-8"))
    card_texts, card_chunks, card_vertices, card_meta = v2.make_card_texts(cards, links)
    card_list = list(card_meta)
    card_matrix = await v2.embed_texts([card_texts[m["cui"]] for m in card_list])
    norms = np.linalg.norm(card_matrix, axis=1, keepdims=True); norms[norms == 0] = 1.0
    card_matrix = card_matrix / norms
    cui_to_row = {m["cui"]: i for i, m in enumerate(card_list)}
    rel_adj = v2.build_umls_relation_adj(cards)

    t0 = time.time()
    guide_dirs = sorted([d for d in v2.GUIDE_ROOT.iterdir()
                         if d.is_dir() and (d / "hypergraph_chunk_entity_relation.hgdb").exists()])
    guide_comps = [v2.DBComponents(d, "guideline") for d in guide_dirs]
    guide_pool = v2.UnifiedPool(guide_comps)
    linker = v2.GuideLinker(guide_pool, links)
    print(f"guide pool ready in {time.time()-t0:.1f}s", flush=True)

    patient_comp_cache, patient_pool_cache, flat_pool_cache = {}, {}, {}
    def get_pools(pid):
        if pid not in patient_comp_cache:
            pc = v2.DBComponents(v2.PATIENT_DB_ROOT / pid, "patient")
            patient_comp_cache[pid] = pc
            patient_pool_cache[pid] = v2.UnifiedPool([pc])
            flat_pool_cache[pid] = v2.UnifiedPool(
                [pc] + guide_comps,
                cards=card_texts, card_matrix=card_matrix, card_meta=card_list,
                card_chunks=card_chunks, card_vertices=card_vertices,
            )
            print(f"[pool] {pid} ready at {time.time()-t0:.1f}s", flush=True)
        return patient_pool_cache[pid], flat_pool_cache[pid]

    client = AsyncOpenAI(api_key=v2.LLM_API_KEY, base_url=v2.LLM_BASE_URL, timeout=180)
    if args.reuse_keywords:
        keywords = json.loads(Path(args.reuse_keywords).read_text(encoding="utf-8"))
    else:
        keywords = await v2.extract_keywords(client, questions)
    output_file(out_root, args, "keywords").write_text(
        json.dumps(keywords, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"keywords extracted in {time.time()-t0:.1f}s", flush=True)

    param = QueryParam(mode="hyper", only_need_context=False, return_type="json",
                       top_k=args.top_k,
                       max_token_for_text_unit=args.max_token_for_text_unit,
                       max_token_for_entity_context=args.max_token_for_entity_context,
                       max_token_for_relation_context=args.max_token_for_relation_context)
    raw = {}
    for q in questions:
        qid, pid = q["id"], q["patient_id"]
        patient_pool, flat_pool = get_pools(pid)
        kw = keywords[qid]
        ll_kw, hl_kw = kw["low_level_keywords"], kw["high_level_keywords"]
        ll_str = ", ".join(str(x) for x in ll_kw)
        hl_str = ", ".join(str(x) for x in hl_kw)
        seed = v2.match_seed_entities(ll_kw, patient_pool)
        q_vec = (await v2.embed_texts([q["question"]]))[0]

        raw[qid] = {"patient_id": pid, "question": q["question"], "keywords": kw}

        # hyper_slayered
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
            g_h, links, cards, max_cards=args.max_cards, inferred_cui=linker.inferred_cui,
            priority_names=seed + linked_guide, query_vec=q_vec,
            card_matrix=card_matrix, cui_to_row=cui_to_row, rel_adj=rel_adj)
        u_texts = [{"id": f"U{i}", "content": card_texts[c], "_layer": "umls"} for i, c in enumerate(umls_cuis)]
        u_entities = [{"entity_name": f"UMLS:{c}", "entity_type": "UMLS_CONCEPT",
                       "description": card_texts[c], "additional_properties": "", "rank": 0,
                       "_layers": ["umls"]} for c in umls_cuis]
        v2.annotate_struct(p_h, patient_pool); v2.annotate_struct(g_h, guide_pool)
        layered_h = v2.merge_structs([p_h, g_h, {"entities": u_entities, "hyperedges": [], "text_units": u_texts}])
        raw[qid]["hyper_layered"] = {
            "structured": layered_h,
            "layer_notes": f"患者层种子={seed[:8]} | 指南链接实体数={len(linked_guide)} | UMLS={umls_cuis}",
            "seed_entities": seed, "linked_guideline_entities": linked_guide[:60], "umls_cuis": umls_cuis,
        }
        # hyper_flat
        flat_h = await v2.retrieve_with_keywords(flat_pool, ll_str, hl_str, param)
        v2.annotate_struct(flat_h, flat_pool)
        raw[qid]["hyper_flat"] = {"structured": flat_h, "layer_notes": f"unified pool: {pid} + {len(guide_comps)} guideline DBs + UMLS cards"}

        # graph_layered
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
            g_g, links, cards, max_cards=args.max_cards, inferred_cui=linker.inferred_cui,
            priority_names=seed + linked_guide_g, query_vec=q_vec,
            card_matrix=card_matrix, cui_to_row=cui_to_row, rel_adj=rel_adj)
        gu_texts = [{"id": f"U{i}", "content": card_texts[c], "_layer": "umls"} for i, c in enumerate(umls_g)]
        gu_entities = [{"entity_name": f"UMLS:{c}", "entity_type": "UMLS_CONCEPT",
                        "description": card_texts[c], "additional_properties": "", "rank": 0,
                        "_layers": ["umls"]} for c in umls_g]
        v2.annotate_struct(p_g, patient_pool); v2.annotate_struct(g_g, guide_pool)
        layered_g = v2.merge_structs([p_g, g_g, {"entities": gu_entities, "hyperedges": [], "text_units": gu_texts}])
        raw[qid]["graph_layered"] = {
            "structured": layered_g,
            "layer_notes": f"普通图 graph模式 患者层种子={seed[:8]} | 指南链接实体数={len(linked_guide_g)} | UMLS={umls_g}",
            "seed_entities": seed, "linked_guideline_entities": linked_guide_g[:60], "umls_cuis": umls_g,
        }
        # graph_flat
        flat_g = await gmod.retrieve_graph_mode(flat_pool, hl_str, param)
        v2.annotate_struct(flat_g, flat_pool)
        raw[qid]["graph_flat"] = {"structured": flat_g, "layer_notes": f"graph unified pool: {pid} + {len(guide_comps)} guideline DBs"}

        print(f"[retr] {qid} seed={len(seed)} linked={len(linked_guide)} umls={len(umls_cuis)} "
              f"e/h/t: hl={len(layered_h['entities'])}/{len(layered_h['hyperedges'])}/{len(layered_h['text_units'])} "
              f"hf={len(flat_h['entities'])}/{len(flat_h['hyperedges'])}/{len(flat_h['text_units'])} "
              f"gl={len(layered_g['entities'])}/{len(layered_g['hyperedges'])}/{len(layered_g['text_units'])} "
              f"gf={len(flat_g['entities'])}/{len(flat_g['hyperedges'])}/{len(flat_g['text_units'])}",
              flush=True)

    output_file(out_root, args, "raw_results").write_text(
        json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    # budget-aligned coverage & contexts
    per_question = {}
    for q in questions:
        qid = q["id"]; per_question[qid] = {}
        for mode in MODES:
            struct = raw[qid][mode]["structured"]
            ctx, inc = bmod.format_budget(
                struct, total_budget=CFG["total_budget"], layer_budgets=CFG["layer_budgets"],
                layer_notes=raw[qid][mode].get("layer_notes"))
            cov = layer_coverage_new(q, inc, pool=None)
            per_question[qid][mode] = {
                "layer_coverage": cov,
                "context_chars": len(ctx),
                "high_order_edges": sum(1 for e in inc.get("hyperedges", []) if len(e.get("entity_set") or []) >= 3),
                "n_entities": len(inc.get("entities", [])),
                "n_hyperedges": len(inc.get("hyperedges", [])),
                "n_text_units": len(inc.get("text_units", [])),
            }
    report = {mode: mean_dict(per_question, mode) for mode in MODES}
    output_file(out_root, args, "summary_retrieval").write_text(json.dumps(
        {"setting": BUDGET_SETTING, "report": report, "per_question": per_question},
        ensure_ascii=False, indent=1), encoding="utf-8")
    lines = [f"# Retrieval summary ({args.dataset_name}_{args.dataset_size}, budget={BUDGET_SETTING})", "",
             "| mode | P | G | U(applicable) | joint_full | joint_mean | ctx_chars | high_order_edges |",
             "|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        r = report[mode]
        u = "NA" if r["umls"] is None else f"{r['umls']:.3f}(n={r['umls_n']})"
        lines.append(f"| {mode} | {r['patient']:.3f} | {r['guideline']:.3f} | {u} | {r['joint_full']}/{len(questions)} | "
                     f"{r['joint_mean']:.3f} | {int(r['context_chars'])} | "
                     f"{round(sum(s['high_order_edges'] for s in per_question.values() if False) ) if False else round(sum(per_question[q][mode]['high_order_edges'] for q in per_question)/len(per_question),1)} |")
    output_file(out_root, args, "summary_retrieval", ext=".md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    print(f"DONE in {time.time()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    logging.getLogger("hyperrag").setLevel(logging.ERROR)
    asyncio.run(main())
