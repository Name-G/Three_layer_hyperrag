"""Context rendering and character-budget formatting shared by the pipelines."""
from __future__ import annotations

from collections import defaultdict

LAYER_ORDER = ["patient", "guideline", "umls", "unknown"]
LAYER_TITLE = {"patient": "患者层", "guideline": "指南层", "umls": "UMLS 层", "unknown": "未标注层"}


def primary_layer(layers):
    ls = set(layers or [])
    for l in ("patient", "guideline", "umls"):
        if l in ls:
            return l
    return "unknown"

def prep_items(struct):
    """Convert structured retrieval results into layer-tagged display items."""
    layers = {k: {"texts": [], "entities": [], "hyperedges": []} for k in LAYER_ORDER}
    for t in struct.get("text_units", []):
        content = str(t.get("content", ""))
        if not content:
            continue
        ls = t.get("_layers") or ([t.get("_layer")] if t.get("_layer") else [])
        layer = primary_layer(ls)
        item = {"id": t.get("id"), "content": content, "_layer": layer, "_layers": [layer]}
        layers[layer]["texts"].append(item)
    for e in struct.get("entities", []):
        name = e.get("entity_name")
        ls = e.get("_layers") or (["umls"] if str(name).startswith("UMLS:") else [])
        layer = primary_layer(ls)
        ld = e.get("_layer_descriptions") or {}
        desc = str(ld.get(layer) or e.get("description") or "")
        desc_show = desc[:240]
        item = dict(e)
        item["description"] = desc_show
        item["_layers"] = [layer]
        item.pop("_layer_descriptions", None)
        layers[layer]["entities"].append(item)
    for e in struct.get("hyperedges", []):
        ls = e.get("_layers") or []
        layer = primary_layer(ls)
        ld = e.get("_layer_descriptions") or {}
        lk = e.get("_layer_keywords") or {}
        desc = str(ld.get(layer) or e.get("description") or "")
        kws = str(lk.get(layer) or e.get("keywords") or "")
        item = dict(e)
        item["description"] = desc[:500]
        item["keywords"] = kws[:300]
        item["_layers"] = [layer]
        item.pop("_layer_descriptions", None)
        item.pop("_layer_keywords", None)
        layers[layer]["hyperedges"].append(item)
    return layers

def entity_line(layer, e):
    return f"- [{layer}] {e.get('entity_name')} ({e.get('entity_type','UNKNOWN')}): {str(e.get('description',''))}"

def edge_line(layer, i, e):
    return (f"[{layer} {i}] arity={len(e.get('entity_set') or [])} "
            f"entities={' | '.join(e.get('entity_set') or [])} "
            f"| desc={e.get('description','')} | kw={e.get('keywords','')} | w={e.get('weight')}")

def format_budget(struct, total_budget=14000, layer_budgets=None, layer_notes=None,
                  max_entities_per_layer=10, max_edges_per_layer=10):
    """Render a prompt context under total/per-layer character budgets and return included items."""
    layers = prep_items(struct)
    out_lines = []
    included = {"entities": [], "hyperedges": [], "text_units": []}
    used_total = 0
    used_layer = defaultdict(int)

    def trim(s, n):
        return s if len(s) <= n else s[:n]

    def add_raw(line):
        nonlocal used_total
        cost = len(line) + 1
        if used_total + cost > total_budget:
            return 0
        out_lines.append(line)
        used_total += cost
        return cost

    def cap_for(layer):
        if layer_budgets is None:
            return total_budget
        return int(layer_budgets.get(layer, 0))

    # notes
    if layer_notes:
        add_raw(trim("【层来源】" + layer_notes, max(0, min(400, total_budget - used_total))))

    # 统一顺序：每层内先原文 source，再实体，再超边
    for layer in LAYER_ORDER:
        grp = layers[layer]
        if not any(grp.values()):
            continue
        layer_cap = cap_for(layer)
        if layer_cap <= 0:
            continue
        # 估算层标题，是否至少能放一个条目
        title = f"【{LAYER_TITLE[layer]}】"
        if used_layer[layer] + len(title) + 1 > layer_cap:
            continue
        if used_total + len(title) + 1 > total_budget:
            continue
        # 只在确实会放入内容时加标题：先看有没有可放条目
        # 直接尝试放标题（若之后放不下条目，保留标题也无妨，但会浪费少量预算）
        title_placed = False

        def ensure_title():
            nonlocal title_placed
            if not title_placed:
                add_raw(title)
                used_layer[layer] += len(title) + 1
                title_placed = True

        # sources
        for idx, t in enumerate(grp["texts"]):
            content = t.get("content", "")
            prefix = f"[Source {len(included['text_units'])+1}][{layer}] "
            remain_total = total_budget - used_total
            remain_layer = layer_cap - used_layer[layer]
            allow = min(remain_total, remain_layer) - len(prefix) - 1
            if allow < 40:
                break
            take = min(len(content), allow)
            ensure_title()
            line = prefix + content[:take]
            cost = len(line) + 1
            if cost > min(total_budget - used_total, layer_cap - used_layer[layer]):
                # 重新按实际可用空间裁
                allow = min(total_budget - used_total, layer_cap - used_layer[layer]) - len(prefix) - 1
                if allow < 40:
                    break
                take = min(len(content), allow)
                line = prefix + content[:take]
                cost = len(line) + 1
            out_lines.append(line)
            used_total += cost
            used_layer[layer] += cost
            t2 = dict(t)
            t2["content"] = content[:take]
            included["text_units"].append(t2)
            if take < len(content):
                break

        # entities
        for e in grp["entities"][:max_entities_per_layer]:
            line = entity_line(layer, e)
            remain_total = total_budget - used_total
            remain_layer = layer_cap - used_layer[layer]
            if len(line) + 1 > min(remain_total, remain_layer):
                continue
            ensure_title()
            out_lines.append(line)
            used_total += len(line) + 1
            used_layer[layer] += len(line) + 1
            included["entities"].append(dict(e))

        # hyperedges
        for i, e in enumerate(grp["hyperedges"][:max_edges_per_layer]):
            line = edge_line(layer, i, e)
            remain_total = total_budget - used_total
            remain_layer = layer_cap - used_layer[layer]
            if len(line) + 1 > min(remain_total, remain_layer):
                continue
            ensure_title()
            out_lines.append(line)
            used_total += len(line) + 1
            used_layer[layer] += len(line) + 1
            included["hyperedges"].append(dict(e))

    return "\n".join(out_lines), included

SETTINGS = {
    "aligned_unbudgeted": {"total_budget": 10**9, "layer_budgets": None},
    "total_14000": {"total_budget": 14000, "layer_budgets": None},
    "layer_14000_p4_g6_u4": {"total_budget": 14000,
                             "layer_budgets": {"patient": 4000, "guideline": 6000, "umls": 4000}},
}
