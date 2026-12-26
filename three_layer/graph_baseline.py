"""HyperRAG native graph-query baseline (binary edges only)."""
from __future__ import annotations

from pathlib import Path
import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hyperrag.utils import truncate_list_by_token_size
from three_layer import core as v2


async def retrieve_graph_mode(pool, relation_kw: str, param):
    """Reproduce HyperRAG operate.graph_query retrieval without an LLM keyword call."""
    if not relation_kw:
        return {"entities": [], "hyperedges": [], "text_units": []}
    results = await pool.relationships_vdb.query(relation_kw, top_k=param.top_k)
    if not results:
        return {"entities": [], "hyperedges": [], "text_units": []}

    best = {}
    for r in results:
        ids = r.get("id_set")
        if not isinstance(ids, (list, tuple)) or len(ids) != 2:
            continue
        key = tuple(sorted(ids))
        attr = pool.graph.edges.get(key)
        if not attr:
            continue
        metric = float(r.get("_metric", 0.0))
        if key in best and best[key].get("_metric", 0.0) >= metric:
            continue
        best[key] = {
            "entity_set": list(ids),
            "description": attr.get("description", ""),
            "keywords": attr.get("keywords", ""),
            "weight": attr.get("weight", 0.0),
            "rank": 2,
            "_metric": metric,
        }
    edge_datas = list(best.values())
    edge_datas.sort(key=lambda x: (x["rank"], x.get("weight", 0.0)), reverse=True)
    edge_datas = truncate_list_by_token_size(
        edge_datas, key=lambda x: x.get("description", ""),
        max_token_size=param.max_token_for_relation_context,
    )

    entity_names = set()
    for e in edge_datas:
        entity_names.update(e["entity_set"])
    node_datas = []
    for en in entity_names:
        v = pool.graph.vertices.get(en)
        if not v:
            continue
        desc = str(v.get("description", ""))
        if len(desc) > 240:
            v = dict(v)
            v["description"] = desc[:240]
        node_datas.append({
            **v,
            "entity_name": en,
            "rank": len(pool.graph.adj.get(en, set())),
        })
    node_datas = truncate_list_by_token_size(
        node_datas, key=lambda x: x.get("description", ""),
        max_token_size=param.max_token_for_entity_context,
    )

    lookup = {}
    for order, e in enumerate(edge_datas):
        key = tuple(sorted(e["entity_set"]))
        attr = pool.graph.edges.get(key, {})
        src = attr.get("source_id", "")
        for cid in [x for x in str(src).split(v2.SEP) if x]:
            if cid not in lookup:
                chunk = pool.text_chunks.data.get(cid)
                if chunk is not None:
                    lookup[cid] = {"data": chunk, "order": order}
    all_text_units = [{"id": k, **v} for k, v in lookup.items()]
    all_text_units.sort(key=lambda x: x["order"])
    all_text_units = truncate_list_by_token_size(
        all_text_units, key=lambda x: x["data"].get("content", ""),
        max_token_size=param.max_token_for_text_unit,
    )

    return {
        "entities": [
            {
                "entity_name": n["entity_name"],
                "entity_type": n.get("entity_type", "UNKNOWN"),
                "description": n.get("description", "UNKNOWN"),
                "additional_properties": n.get("additional_properties", "UNKNOWN"),
                "rank": n["rank"],
            }
            for n in node_datas
        ],
        "hyperedges": [
            {
                "entity_set": e["entity_set"],
                "description": e.get("description", ""),
                "keywords": e.get("keywords", ""),
                "weight": e.get("weight", 0.0),
                "rank": e["rank"],
            }
            for e in edge_datas
        ],
        "text_units": [t["data"] for t in all_text_units],
    }
