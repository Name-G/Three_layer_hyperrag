"""Shared three-layer hypergraph retrieval primitives.

Provides read-only loading of graph databases, unified layered/flat pools,
two-route hypergraph retrieval, patient-to-guideline entity linking and UMLS
concept-card selection.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    THREE_LAYER_ROOT, EMB_MODEL_PATH, EMB_DIM,
    LLM_BASE_URL, LLM_MODEL, LLM_API_KEY,
)
from hyperdb import HypergraphDB  # noqa: E402
from nano_vectordb import NanoVectorDB  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from hyperrag.base import QueryParam  # noqa: E402
from hyperrag.operate import (  # noqa: E402
    _build_entity_query_context,
    _build_relation_query_context,
)
from openai import AsyncOpenAI  # noqa: E402

PATIENT_DB_ROOT = THREE_LAYER_ROOT / "Patient_database"
PATIENT_DB = PATIENT_DB_ROOT / "patient001"
GUIDE_ROOT = THREE_LAYER_ROOT / "CKM_database"
PROCESSED = THREE_LAYER_ROOT / "processed"
SEP = "<SEP>"
_model = None

GUIDE_ALIASES = {
    "尿微量白蛋白/肌酐比值": ["尿白蛋白/肌酐比", "UACR", "尿白蛋白肌酐比值"],
    "ABI": ["踝臂指数"],
    "ABI检查": ["踝臂指数", "ABI"],
    "糖化血红蛋白": ["糖化血红蛋白", "HBA1C"],
    "低密度脂蛋白胆固醇": ["低密度脂蛋白胆固醇", "LDL-C"],
    "高密度脂蛋白胆固醇": ["高密度脂蛋白胆固醇", "HDL-C"],
    "总胆固醇": ["总胆固醇", "TC"],
}

SEED_ALIASES = {
    "LDL-C": ["低密度脂蛋白", "低密度脂蛋白胆固醇"],
    "HDL-C": ["高密度脂蛋白", "高密度脂蛋白胆固醇"],
    "HbA1c": ["糖化血红蛋白", "HBA1C", "%HBA1C"],
    "UACR": ["尿微量白蛋白/肌酐比值", "尿微量白蛋白/尿肌酐"],
    "ABI": ["ABI检查"],
}

def norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s).lower())

def fact_in_text(aliases: list[str], text_norm: str) -> bool:
    return any(norm(a) in text_norm for a in aliases)

def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(
            EMB_MODEL_PATH,
            device="cpu",
            prompts={
                "query": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
                "document": "",
            },
        )
    return _model

async def embed_texts(texts, prompt_name="document"):
    arr = get_model().encode(texts, convert_to_numpy=True, prompt_name=prompt_name)
    return arr.astype("float32")

class DBComponents:
    """Read-only loader for one hypergraph database."""

    def __init__(self, path: Path, layer: str):
        self.name = path.name
        self.path = path
        self.layer = layer
        self.text_chunks = json.loads((path / "kv_store_text_chunks.json").read_text(encoding="utf-8"))
        self.hg = HypergraphDB()
        self.hg.load(str(path / "hypergraph_chunk_entity_relation.hgdb"))
        self.entity_client = NanoVectorDB(EMB_DIM, storage_file=str(path / "vdb_entities.json"))
        self.rel_client = NanoVectorDB(EMB_DIM, storage_file=str(path / "vdb_relationships.json"))

class UnifiedGraph:
    """Merge several sub-databases into one read-only graph by entity and hyperedge keys."""

    def __init__(self, comps: list[DBComponents], synthetic_vertices=None, synthetic_chunks=None):
        self.vertices = {}
        self.edges = {}
        self.adj = defaultdict(set)
        _vraw = defaultdict(list)
        _eraw = defaultdict(list)
        for comp in comps:
            for v in comp.hg.all_v:
                data = comp.hg.v(v) or {}
                _vraw[v].append((comp.layer, dict(data)))
            for e in comp.hg.all_e:
                key = tuple(sorted(set(e)))
                data = comp.hg.e(e) or {}
                _eraw[key].append((comp.layer, dict(data)))
        for v, entries in _vraw.items():
            types = Counter(x.get("entity_type", "UNKNOWN") for _, x in entries if x.get("entity_type"))
            entity_type = types.most_common(1)[0][0] if types else "UNKNOWN"
            descs, srcs, props, layers = [], [], [], set()
            layer_descs = defaultdict(list)
            for layer, x in entries:
                layers.add(layer)
                if x.get("description"):
                    ds = split_sep(x["description"])
                    descs.extend(ds)
                    layer_descs[layer].extend(ds)
                if x.get("source_id"):
                    srcs.extend(split_sep(x["source_id"]))
                if x.get("additional_properties"):
                    props.extend(split_sep(x["additional_properties"]))
            self.vertices[v] = {
                "entity_name": v,
                "entity_type": entity_type,
                "description": SEP.join(uniq_keep(descs)),
                "source_id": SEP.join(uniq_keep(srcs)),
                "additional_properties": SEP.join(uniq_keep(props)),
                "_layers": sorted(layers),
                "_layer_descriptions": {l: SEP.join(uniq_keep(ds)) for l, ds in layer_descs.items()},
            }
        for key, entries in _eraw.items():
            descs, kws, srcs, weights, layers = [], [], [], [], set()
            layer_descs, layer_kws = defaultdict(list), defaultdict(list)
            for layer, x in entries:
                layers.add(layer)
                if x.get("description"):
                    ds = split_sep(x["description"])
                    descs.extend(ds)
                    layer_descs[layer].extend(ds)
                if x.get("keywords"):
                    ks = split_sep(x["keywords"])
                    kws.extend(ks)
                    layer_kws[layer].extend(ks)
                if x.get("source_id"):
                    srcs.extend(split_sep(x["source_id"]))
                try:
                    weights.append(float(x.get("weight", 0)))
                except Exception:
                    pass
            self.edges[key] = {
                "description": SEP.join(uniq_keep(descs)),
                "keywords": SEP.join(uniq_keep(kws)),
                "source_id": SEP.join(uniq_keep(srcs)),
                "weight": sum(weights) if weights else 0.0,
                "_layers": sorted(layers),
                "_layer_descriptions": {l: SEP.join(uniq_keep(ds)) for l, ds in layer_descs.items()},
                "_layer_keywords": {l: SEP.join(uniq_keep(ks)) for l, ks in layer_kws.items()},
            }
            for v in key:
                self.adj[v].add(key)
        if synthetic_vertices:
            for v, data in synthetic_vertices.items():
                nd = dict(data)
                nd["_layers"] = ["umls"]
                self.vertices[v] = nd
                self.adj.setdefault(v, set())
        self.synthetic_chunks = synthetic_chunks or {}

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
        return set(self.adj.get(v_id, set()))

    async def get_nbr_v_of_hyperedge(self, e_tuple):
        return list(tuple(sorted(set(e_tuple))))

    async def get_nbr_v_of_vertex(self, v_id, exclude_self=True):
        out = set()
        for e in self.adj.get(v_id, ()):
            out.update(e)
        if exclude_self:
            out.discard(v_id)
        return out

class UnifiedChunks:
    def __init__(self, chunks: dict):
        self.data = chunks

    async def get_by_id(self, cid):
        return self.data.get(cid)

class UnifiedVDB:
    """Global vector search across sub-databases, optionally including UMLS card vectors."""

    def __init__(self, clients, kind: str, synthetic_matrix=None, synthetic_meta=None, threshold=0.2):
        self.clients = clients
        self.kind = kind  # "entity" | "relation"
        self.threshold = threshold
        self.synthetic_matrix = synthetic_matrix
        self.synthetic_meta = synthetic_meta or []

    async def query(self, query_text: str, top_k: int = 60):
        vec = (await embed_texts([query_text]))[0]
        results = []
        for client in self.clients:
            try:
                rs = client.query(query=vec, top_k=top_k, better_than_threshold=self.threshold)
            except Exception:
                rs = []
            for r in rs:
                metric = float(r.get("__metrics__", r.get("distance", 0.0)))
                results.append({**r, "id": r.get("__id__"), "distance": metric, "_metric": metric})
        if self.synthetic_matrix is not None and len(self.synthetic_meta):
            sims = self.synthetic_matrix @ vec  # both normalized? normalize to cosine
            vn = np.linalg.norm(vec) or 1.0
            mn = np.linalg.norm(self.synthetic_matrix, axis=1)
            cos = sims / (mn * vn + 1e-9)
            idx = np.where(cos >= self.threshold)[0]
            for i in idx:
                meta = self.synthetic_meta[int(i)]
                results.append({**meta, "id": meta.get("__id__"), "distance": float(cos[i]), "_metric": float(cos[i])})
        # 去重：entity 按 entity_name，relation 按 id_set
        best = {}
        for r in results:
            if self.kind == "entity":
                key = r.get("entity_name")
            else:
                ids = r.get("id_set")
                key = tuple(sorted(ids)) if isinstance(ids, (list, tuple)) else str(ids)
            if key not in best or r["_metric"] > best[key]["_metric"]:
                best[key] = r
        out = sorted(best.values(), key=lambda x: x["_metric"], reverse=True)
        return out[:top_k]

def split_sep(s: str):
    return [x for x in str(s).split(SEP) if x]

def uniq_keep(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out

class UnifiedPool:
    def __init__(self, comps, cards=None, card_matrix=None, card_meta=None, card_chunks=None,
                 card_vertices=None):
        chunks = {}
        for c in comps:
            for cid, val in c.text_chunks.items():
                d = dict(val) if isinstance(val, dict) else {"content": str(val)}
                d["_layer"] = c.layer
                chunks[cid] = d
        if card_chunks:
            for cid, val in card_chunks.items():
                d = dict(val)
                d["_layer"] = "umls"
                chunks[cid] = d
        self.content_layers = defaultdict(set)
        for c in comps:
            for val in c.text_chunks.values():
                content = val.get("content", "") if isinstance(val, dict) else str(val)
                if content:
                    self.content_layers[content].add(c.layer)
        if card_chunks:
            for val in card_chunks.values():
                content = val.get("content", "") if isinstance(val, dict) else str(val)
                if content:
                    self.content_layers[content].add("umls")
        self.text_chunks = UnifiedChunks(chunks)
        self.graph = UnifiedGraph(comps, synthetic_vertices=card_vertices, synthetic_chunks=card_chunks)
        self.entities_vdb = UnifiedVDB(
            [c.entity_client for c in comps], "entity",
            synthetic_matrix=card_matrix, synthetic_meta=card_meta)
        self.relationships_vdb = UnifiedVDB([c.rel_client for c in comps], "relation")
        self.vertices = self.graph.vertices

def make_card_texts(cards: dict, links: dict):
    aliases = defaultdict(list)
    for ent, rec in links.items():
        if isinstance(rec, dict) and rec.get("match"):
            aliases[rec["match"]["cui"]].append(ent)
    card_texts, card_chunks, card_vertices, card_meta = {}, {}, {}, []
    for cui, card in sorted(cards.items()):
        pref = card.get("preferred_name") or card.get("names", [{}])[0].get("str") or cui
        zhs = uniq_keep(aliases.get(cui, []))[:12]
        sty = "; ".join(card.get("sty", []))
        atc = "; ".join(f"{a.get('code')} {a.get('str')}" for a in card.get("atc", [])[:4])
        rels = "; ".join(
            f"{r.get('rela') or r.get('rel')}:{r.get('other_name')}"
            for r in card.get("relations", [])[:5]
            if r.get("other_name")
        )
        definition = card.get("definition") or ""
        syns = uniq_keep([n.get("str") for n in card.get("names", []) if n.get("str")])[:10]
        text = (
            f"UMLS概念: {pref} | CUI: {cui} | 英文同义: {', '.join(syns)} | 中文映射: {', '.join(zhs)} | "
            f"语义类型: {sty} | ATC: {atc} | 定义: {definition} | 关系: {rels}"
        )
        card_texts[cui] = text
        cid = f"umlschunk-{cui}"
        card_chunks[cid] = {"content": text, "source": "UMLS", "cui": cui}
        vname = f"UMLS:{cui}"
        card_vertices[vname] = {
            "entity_name": vname,
            "entity_type": "UMLS_CONCEPT",
            "description": text,
            "source_id": cid,
            "additional_properties": f"CUI:{cui}",
        }
        card_meta.append({"__id__": f"umls-{cui}", "entity_name": vname, "cui": cui})
    return card_texts, card_chunks, card_vertices, card_meta

def _dedupe(items, key_fn):
    seen, out = set(), []
    for x in items:
        k = key_fn(x)
        if k in seen:
            continue
        seen.add(k)
        out.append(x)
    return out

async def retrieve_with_keywords(pool: UnifiedPool, entity_kw: str, relation_kw: str, param: QueryParam):
    ent_ctx, rel_ctx = None, None
    if entity_kw:
        try:
            ent_ctx = await _build_entity_query_context(
                entity_kw, pool.graph, pool.entities_vdb, pool.text_chunks, param
            )
        except Exception as e:
            print(f"[warn] entity ctx error: {e}", flush=True)
    if relation_kw:
        try:
            rel_ctx = await _build_relation_query_context(
                relation_kw, pool.graph, pool.entities_vdb, pool.relationships_vdb,
                pool.text_chunks, param
            )
        except Exception as e:
            print(f"[warn] relation ctx error: {e}", flush=True)
    ents, edges, texts = [], [], []
    for ctx in (ent_ctx, rel_ctx):
        if not ctx:
            continue
        ents.extend(ctx.get("entities", []))
        edges.extend(ctx.get("hyperedges", []))
        texts.extend(ctx.get("text_units", []))
    ents = _dedupe(ents, lambda x: x.get("entity_name"))
    edges = _dedupe(edges, lambda x: tuple(sorted(x.get("entity_set") or [])))
    texts = _dedupe(texts, lambda x: x.get("content"))
    return {"entities": ents, "hyperedges": edges, "text_units": texts}

def match_seed_entities(keywords: list[str], pool: UnifiedPool):
    """Map low-level keywords to patient-graph vertices using exact/alias matching first."""
    expanded = []
    for kw in keywords:
        expanded.append(kw)
        for k, alist in SEED_ALIASES.items():
            if norm(kw) == norm(k):
                expanded.extend(alist)
    vertices = []
    for v in pool.vertices:
        if v.startswith("UMLS:"):
            continue
        if len(str(v)) > 40 or re.search(r"[。；;\n]", str(v)):
            continue
        nv = norm(v)
        if len(nv) < 2:
            continue
        vertices.append((v, nv))
    out = []
    for kw in expanded:
        nk = norm(kw)
        if not nk or len(nk) < 2:
            continue
        exact = [v for v, nv in vertices if nk == nv]
        if exact:
            out.extend(exact)
            continue
        # 仅在没有精确命中时做保守子串匹配；避免“糖尿病”扩成所有含糖尿病的实体
        if len(nk) >= 4 and re.search(r"[一-鿿]", nk):
            cands = []
            for v, nv in vertices:
                if len(nv) < 4:
                    continue
                if (nk in nv or nv in nk) and max(len(nk), len(nv)) <= 1.6 * min(len(nk), len(nv)) + 2:
                    cands.append((abs(len(nv) - len(nk)), v))
            cands.sort()
            out.extend(v for _, v in cands[:5])
    return uniq_keep(out)

class GuideLinker:
    def __init__(self, guide_pool: UnifiedPool, links: dict):
        self.pool = guide_pool
        self.links = links
        self.norm_to_vertices = defaultdict(list)
        # 过滤掉指南图里整句/长段落型“实体”，避免链接噪声
        vertices_list = []
        for v in guide_pool.vertices:
            if v.startswith("UMLS:"):
                continue
            sv = str(v)
            if len(sv) > 40 or re.search(r"[。；;\n]", sv):
                continue
            vertices_list.append(v)
        self.vertices_list = vertices_list
        self.norm_vertices = [(v, norm(v)) for v in self.vertices_list]
        for v in self.vertices_list:
            self.norm_to_vertices[norm(v)].append(v)
        self.cui_to_vertices = defaultdict(list)
        for v in self.vertices_list:
            rec = links.get(v)
            if isinstance(rec, dict) and rec.get("match"):
                self.cui_to_vertices[rec["match"]["cui"]].append(v)
        self.inferred_cui = {}

    def link(self, seed_entities: list[str]):
        linked = []
        for s in seed_entities:
            ns = norm(s)
            if not ns:
                continue
            cands = []
            cands.extend(self.norm_to_vertices.get(ns, []))
            seed_cui = None
            rec = self.links.get(s)
            if isinstance(rec, dict) and rec.get("match"):
                seed_cui = rec["match"]["cui"]
                cands.extend(self.cui_to_vertices.get(seed_cui, []))
            for pat in GUIDE_ALIASES.get(s, []):
                np_ = norm(pat)
                cands.extend(self.norm_to_vertices.get(np_, []))
            # 只在没有精确命中时做保守子串匹配，限制长度比例和每 seed 命中数
            if not cands and len(ns) >= 4 and re.search(r"[一-鿿]", ns):
                fuzzy = []
                for v, nv in self.norm_vertices:
                    if len(nv) < 4:
                        continue
                    if (ns in nv or nv in ns) and max(len(ns), len(nv)) <= 1.6 * min(len(ns), len(nv)) + 2:
                        fuzzy.append((abs(len(nv) - len(ns)), v))
                fuzzy.sort()
                cands.extend(v for _, v in fuzzy[:5])
            uniq_c = uniq_keep(cands)[:10]
            if seed_cui:
                for v in uniq_c:
                    self.inferred_cui.setdefault(v, seed_cui)
            linked.extend(uniq_c)
        return uniq_keep(linked)

def build_umls_relation_adj(cards: dict):
    """Build an undirected UMLS relation adjacency map for card expansion."""
    adj = defaultdict(set)
    noisy_rel = {"AQ", "SY", "RN"}
    noisy_rela = {"subset_includes_concept", "has_permuted_term", "permuted_term_of", "same_as"}
    for cui, card in cards.items():
        for r in card.get("relations", []) or []:
            oc = r.get("other_cui")
            rel = r.get("rel")
            rela = r.get("rela")
            if not oc or oc == cui:
                continue
            if rel in noisy_rel or rela in noisy_rela:
                continue
            adj[cui].add(oc)
            adj[oc].add(cui)
    return adj

def select_umls_cards(guideline_struct: dict, links: dict, cards: dict, max_cards=8,
                      inferred_cui=None, priority_names=None,
                      query_vec=None, card_matrix=None, cui_to_row=None,
                      rel_adj=None, expansion_hops=2, max_names=400):
    """Select UMLS cards from guideline entities via CUI expansion and query similarity."""
    inferred_cui = inferred_cui or {}
    direct = set()

    norm_links = {}
    norm_link_keys = []
    for k, rec in links.items():
        if isinstance(rec, dict) and rec.get("match"):
            nk = norm(k)
            norm_links[nk] = rec["match"]["cui"]
            norm_link_keys.append((k, nk, rec["match"]["cui"]))

    # 卡片标准名/同义词的精确名查询
    name_to_cui = {}
    for cui, card in cards.items():
        names = [card.get("preferred_name")] + [n.get("str") for n in card.get("names", [])]
        for nm in names:
            if nm:
                name_to_cui.setdefault(norm(nm), cui)

    def add_name(name):
        if not name:
            return
        nn = norm(name)
        if not nn:
            return
        nn_base = norm(re.sub(r"[（(].*?[)）]", "", str(name)))
        cui = norm_links.get(nn) or name_to_cui.get(nn) or norm_links.get(nn_base) or name_to_cui.get(nn_base) or inferred_cui.get(name)
        # 精确失败时，仅允许很保守的后缀/盐型差异（差 <= 2 字），例如 阿托伐他汀 ↔ 阿托伐他汀钙
        if not cui and 4 <= len(nn) <= 24:
            best = None
            for cand_nn in {nn, nn_base}:
                if len(cand_nn) < 4:
                    continue
                for k, nk, kc in norm_link_keys:
                    if len(k) > 24 or len(nk) < 4:
                        continue
                    if cand_nn == nk:
                        best = (k, nk, kc)
                        break
                    if (cand_nn in nk or nk in cand_nn) and abs(len(cand_nn) - len(nk)) <= 2:
                        if best is None or len(nk) > len(best[1]):
                            best = (k, nk, kc)
                if best:
                    break
            if best:
                cui = best[2]
        if cui and cui in cards:
            direct.add(cui)

    names = []
    seen_n = set()
    def add_names(seq):
        for nm in seq:
            if nm and nm not in seen_n:
                seen_n.add(nm)
                names.append(nm)
                if len(names) >= max_names:
                    return
    add_names(priority_names or [])
    add_names([e.get("entity_name") for e in guideline_struct.get("entities", [])])
    edge_names = []
    for edge in guideline_struct.get("hyperedges", []):
        edge_names.extend(edge.get("entity_set") or [])
    add_names(edge_names)
    for nm in names:
        add_name(nm)

    cand = set(direct)
    frontier = set(direct)
    if rel_adj:
        for _ in range(max(0, expansion_hops)):
            nf = set()
            for c in frontier:
                nf.update(rel_adj.get(c, ()))
            nf -= cand
            cand.update(nf)
            frontier = nf
            if not frontier:
                break
    cand_cards = [c for c in cand if c in cards]

    if query_vec is not None and card_matrix is not None and cui_to_row is not None:
        qv = np.asarray(query_vec, dtype="float32")
        qn = float(np.linalg.norm(qv)) or 1.0
        qv = qv / qn
        rows = [cui_to_row[c] for c in cand_cards if c in cui_to_row]
        cuis_ok = [c for c in cand_cards if c in cui_to_row]
        if rows:
            sims = card_matrix[rows] @ qv
            scored = []
            for c, sim in zip(cuis_ok, sims):
                # 直接链接到的概念给很小的优先级偏置，不做硬截断
                score = float(sim) + (0.02 if c in direct else 0.0)
                scored.append((score, c))
            scored.sort(key=lambda x: x[0], reverse=True)
            return [c for _, c in scored[:max_cards]]

    # 无问题向量时的退路：direct 优先，再按原顺序补
    ordered = list(direct) + [c for c in cand_cards if c not in direct]
    return ordered[:max_cards]

def merge_structs(parts: list[dict]):
    ents, edges, texts = [], [], []
    for p in parts:
        if not p:
            continue
        ents.extend(p.get("entities", []))
        edges.extend(p.get("hyperedges", []))
        texts.extend(p.get("text_units", []))
    return {
        "entities": _dedupe(ents, lambda x: x.get("entity_name")),
        "hyperedges": _dedupe(edges, lambda x: tuple(sorted(x.get("entity_set") or []))),
        "text_units": _dedupe(texts, lambda x: x.get("content")),
    }

def annotate_struct(struct: dict, pool: UnifiedPool):
    """Attach source layer annotations to retrieved entities, hyperedges and text units."""
    for e in struct.get("entities", []):
        name = e.get("entity_name")
        v = pool.graph.vertices.get(name, {})
        e["_layers"] = list(v.get("_layers", ["umls"] if str(name).startswith("UMLS:") else []))
        if v.get("_layer_descriptions"):
            e["_layer_descriptions"] = v["_layer_descriptions"]
    for e in struct.get("hyperedges", []):
        key = tuple(sorted(e.get("entity_set") or []))
        attr = pool.graph.edges.get(key, {})
        layers = attr.get("_layers")
        if not layers:
            layers = sorted({l for v in key for l in pool.graph.vertices.get(v, {}).get("_layers", [])})
        e["_layers"] = list(layers)
        if attr.get("_layer_descriptions"):
            e["_layer_descriptions"] = attr["_layer_descriptions"]
        if attr.get("_layer_keywords"):
            e["_layer_keywords"] = attr["_layer_keywords"]
    for t in struct.get("text_units", []):
        if "_layers" in t and t["_layers"]:
            continue
        content = t.get("content", "")
        layers = pool.content_layers.get(content, set())
        if layers:
            t["_layers"] = sorted(layers)
            if len(layers) == 1:
                t["_layer"] = next(iter(layers))
        elif "UMLS概念:" in content:
            t["_layers"] = ["umls"]
            t["_layer"] = "umls"
        else:
            # 有些 chunk 是上下文化后的截断文本；用内容子串做一次兜底匹配
            for c, ls in pool.content_layers.items():
                if content and (content in c or c in content):
                    t["_layers"] = sorted(ls)
                    break
            else:
                t["_layers"] = ["unknown"]
    return struct

def layer_texts(struct: dict) -> dict:
    d = {"patient": [], "guideline": [], "umls": []}
    for t in struct.get("text_units", []):
        layers = t.get("_layers") or ([t.get("_layer")] if t.get("_layer") else [])
        for l in layers:
            if l in d:
                d[l].append(t.get("content", ""))
    for e in struct.get("entities", []):
        ld = e.get("_layer_descriptions") or {}
        for l in e.get("_layers") or []:
            if l in d:
                desc = ld.get(l, e.get("description", "")) if ld else e.get("description", "")
                d[l].append(str(e.get("entity_name", "")) + "\n" + str(desc))
    for e in struct.get("hyperedges", []):
        ld = e.get("_layer_descriptions") or {}
        lk = e.get("_layer_keywords") or {}
        for l in e.get("_layers") or []:
            if l in d:
                desc = ld.get(l, e.get("description", "")) if ld else e.get("description", "")
                kws = lk.get(l, e.get("keywords", "")) if lk else e.get("keywords", "")
                txt = (" ".join(str(x) for x in (e.get("entity_set") or [])) + "\n" +
                       str(desc) + "\n" + str(kws))
                d[l].append(txt)
    return {k: norm("\n".join(v)) for k, v in d.items()}

def parse_keywords(text: str):
    try:
        return json.loads(text)
    except Exception:
        pass
    for m in re.finditer(r"\{.*\}", text or "", re.S):
        try:
            return json.loads(m.group(0))
        except Exception:
            continue
    raise ValueError(f"cannot parse json: {text[:200]!r}")

async def extract_keywords(client: AsyncOpenAI, questions):
    out = {}
    for q in questions:
        prompt = (
            "从下面的临床问题中抽取检索关键词。只输出 JSON 对象，包含两个键：\n"
            "  low_level_keywords: 具体临床实体/指标/药物/检查，必须保留问题中的中文原文术语"
            "（例如 糖化血红蛋白、尿微量白蛋白/肌酐比值、达格列净、踝臂指数、低密度脂蛋白），"
            "可同时附英文缩写或标准英文名；问题中出现的英文缩写也要补充其中文标准名"
            "（如 LDL-C→低密度脂蛋白胆固醇、HDL-C→高密度脂蛋白胆固醇）；不要只输出英文翻译。\n"
            "  high_level_keywords: 高阶主题/疾病管理/指南/分期概念。\n"
            f"问题：{q['question']}\n"
            '输出格式：{"low_level_keywords": [...], "high_level_keywords": [...]}'
        )
        for attempt in range(3):
            try:
                r = await client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=2000,
                    temperature=0 if attempt == 0 else 0.3,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
                kw = parse_keywords(r.choices[0].message.content or "")
                if not kw.get("low_level_keywords") or not kw.get("high_level_keywords"):
                    raise ValueError("missing keyword list")
                out[q["id"]] = kw
                print(f"[kw] {q['id']} ok", flush=True)
                break
            except Exception as e:
                if attempt == 2:
                    raise
                await asyncio.sleep(2)
    return out
