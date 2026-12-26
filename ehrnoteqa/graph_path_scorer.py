"""EHR200 普通图消融：严格 graph_query 候选 + 路径枚举 + MLP(DDE)/K-HNN 打分 + 第二种交付预算。

流程对应方法图：
  1. 候选来自 HyperRAG 原版两路 builder 的合并结果（ret200_hyperrag_builder.struct.json）；
  2. 以 entity path 的 top-60 实体为种子，在候选超边上枚举 seed→e1→member→e2（≤2 跳）；
  3. 对候选路径构造三元组，用 MLP(DDE) 或 K-HNN 打分器给边打分，路径分=路径上边分均值；
  4. 交付：
       - 超边最多 10 条，且 description 累计 ≤ 3200 token（HyperRAG 两路合计上限）；
       - 实体最多 10 个；
       - source 块累计 ≤ 3200 token（HyperRAG 两路合计上限）；
  5. 分别输出 MLP(DDE) 与 K-HNN 两个打分器版本的 delivery。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import EHR_CACHE, OUTPUT_ROOT, MODEL_ROOT, resolve  # noqa: E402
from common.struct_features import make_features, khnn_local_features  # noqa: E402
from graph_build.build_hypergraph import build_graph  # noqa: E402

SEP = "<SEP>"
STOPW = {"the", "and", "for", "with", "from", "that", "this", "were", "was", "are",
         "his", "her", "its", "their", "what", "which", "who", "whom", "when",
         "where", "how", "did", "does", "has", "have", "had", "one", "two", "also",
         "into", "over", "can", "may", "should", "would", "why", "not"}


class MLP(nn.Module):
    def __init__(self, din, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def encode_chunked(emb, texts, chunk=512):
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


def link_topics(names, text, qwords, keep_max=8):
    scored = []
    for n in names:
        ln = n.lower()
        if len(ln) >= 6 and re.search(r"(?<![a-z0-9])" + re.escape(ln) + r"(?![a-z0-9])", text):
            scored.append((2.0, len(ln), n))
            continue
        ts = [w for w in re.findall(r"[a-z]+", ln) if len(w) >= 3 and w not in STOPW]
        if not ts:
            continue
        hit = sum(1 for w in ts if w in qwords)
        if hit and hit / len(ts) >= 0.5:
            scored.append((hit / len(ts), len(ln), n))
    scored.sort(reverse=True)
    keep = []
    for _, _, n in scored:
        if any(n.lower() in o.lower() or o.lower() in n.lower() for o in keep):
            continue
        keep.append(n)
        if len(keep) >= keep_max:
            break
    return keep


def trunc_tokens(items, enc, key, max_tokens):
    out, total = [], 0
    for it in items:
        n = len(enc.encode(key(it)))
        if total + n > max_tokens and out:
            break
        out.append(it)
        total += n
    return out


def format_capped(qid, q, st, layer_notes):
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
    ap.add_argument("--builder-struct", default=str(OUTPUT_ROOT / "ehrnoteqa" / "ret200_hyperrag_graph_query.struct.json"))
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset_200.json"))
    ap.add_argument("--raw", default=str(EHR_CACHE / "raw_200.jsonl"))
    ap.add_argument("--keywords", default=str(EHR_CACHE / "keywords_200.json"))
    ap.add_argument("--max-entities", type=int, default=10)
    ap.add_argument("--max-hyperedges", type=int, default=10)
    ap.add_argument("--max-source-tokens", type=int, default=3200)
    ap.add_argument("--max-relation-tokens", type=int, default=3200)
    ap.add_argument("--scorer-topn", type=int, default=200)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scorer-dir", default=str(MODEL_ROOT))
    ap.add_argument("--out-dir", default=str(OUTPUT_ROOT / "ehrnoteqa"))
    ap.add_argument("--variants", default="mlp_dde,khnn")
    ap.add_argument("--prefix", default="ret200_hyperrag_graph_path")
    ap.add_argument("--graph-mode", action="store_true", default=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import tiktoken
    from common.embedder import Embedder

    enc = tiktoken.encoding_for_model("gpt-4o")
    qlist = json.loads((ROOT / args.subset).read_text(encoding="utf-8"))
    qs = {q["id"]: q for q in qlist}
    ids = [q["id"] for q in qlist]
    if args.limit:
        ids = ids[: args.limit]
    kws = json.loads((ROOT / args.keywords).read_text(encoding="utf-8"))
    builder_structs = json.loads((ROOT / args.builder_struct).read_text(encoding="utf-8"))

    # 每患者图仅用于 source_id 映射，不调用 LLM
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

    # 收集 scorer 需要的实体名和超边文本
    name_set, edge_text_set = set(), set()
    for qid in ids:
        st = builder_structs[qid]
        for e in st.get("entities", []):
            name_set.add(str(e.get("entity_name")))
        for e in st.get("hyperedges", []):
            for x in e.get("entity_set") or []:
                name_set.add(str(x))
            edge_text_set.add(((e.get("keywords") or "") + ". " + (e.get("description") or "")).strip())
    names = sorted(name_set)
    edge_texts = sorted(edge_text_set)
    print(f"questions {len(ids)}; unique names {len(names)} / edge texts {len(edge_texts)}", flush=True)

    emb = Embedder(device=args.device, batch_size=16)
    t0 = time.time()
    nm_mat = encode_chunked(emb, names)
    nm_mat = nm_mat / np.clip(np.linalg.norm(nm_mat, axis=1, keepdims=True), 1e-9, None)
    nm = {n: nm_mat[i] for i, n in enumerate(names)}
    print(f"names encoded {time.time()-t0:.1f}s", flush=True)
    t1 = time.time()
    rm_mat = encode_chunked(emb, edge_texts)
    rm_mat = rm_mat / np.clip(np.linalg.norm(rm_mat, axis=1, keepdims=True), 1e-9, None)
    rm = {t: rm_mat[i] for i, t in enumerate(edge_texts)}
    print(f"edge texts encoded {time.time()-t1:.1f}s", flush=True)

    all_variants = {
        "mlp_dde": {
            "ckpt": "model_medical_cross_sh.pt",
            "struct": "dde",
        },
        "khnn": {
            "ckpt": "model_medical_khnn_local_cross_sh.pt",
            "struct": "khnn_local",
        },
    }
    want = [v.strip() for v in args.variants.split(",") if v.strip()]
    variants = {k: all_variants[k] for k in want if k in all_variants}
    for v in variants.values():
        ckpt_p = Path(v["ckpt"])
        if not ckpt_p.is_absolute():
            ckpt_p = Path(args.scorer_dir) / ckpt_p
        ck = torch.load(ckpt_p, map_location="cpu")
        m = MLP(ck["dim"]); m.load_state_dict(ck["state"]); m.eval()
        v["model"] = m; v["dim"] = ck["dim"]
        print(f"loaded {ckpt_p} dim={ck['dim']} struct={v['struct']}", flush=True)

    outs = {name: [] for name in variants}
    stats = {name: [] for name in variants}
    for qi, qid in enumerate(ids, 1):
        q = qs[qid]
        st0 = builder_structs[qid]
        edges = st0.get("hyperedges", [])
        ents_map = {str(e.get("entity_name")): dict(e) for e in st0.get("entities", [])}
        gverts = patient_graphs[qid]["vertices"]
        edge_src = patient_graphs[qid]["edge_src"]
        # 标准化候选边
        cand_edges = []
        for e in edges:
            members = []
            for x in e.get("entity_set") or []:
                x = str(x)
                if x not in members:
                    members.append(x)
            if len(members) < 2:
                continue
            cand_edges.append({
                "entity_set": members,
                "description": e.get("description") or "",
                "keywords": e.get("keywords") or "",
                "weight": float(e.get("weight") or 0),
                "key": tuple(sorted(set(members))),
            })
        cand_edges = list({e["key"]: e for e in cand_edges}.values())
        # graph_query 是单关系路，没有 entity path 的 top-60 种子；除返回实体外，
        # 把候选二元边的端点也加入种子（与 32 题 graph 模式口径一致），否则无法覆盖
        # 未落在返回实体列表里的候选边。
        seed_names = [str(e.get("entity_name")) for e in st0.get("entities", [])[:60]]
        if len(seed_names) < 120:
            seen_seed = set(seed_names)
            for ce in cand_edges:
                for m in ce["entity_set"]:
                    if m not in seen_seed:
                        seen_seed.add(m)
                        seed_names.append(m)
                    if len(seed_names) >= 120:
                        break
                if len(seed_names) >= 120:
                    break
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

        kw = kws.get(qid) or {}
        ll = kw.get("ll") or []
        text = (q["question"] + " " + ", ".join(str(x) for x in ll)).lower()
        qwords = set(re.findall(r"[a-z]+", text))
        qv = emb.encode_one(q["question"])
        qv = qv / max(float(np.linalg.norm(qv)), 1e-9)
        edge_vec = {}
        for ei, e in enumerate(cand_edges):
            et = ((e["keywords"] or "") + ". " + (e["description"] or "")).strip()
            edge_vec[ei] = rm[et]
        # 公式排序用于挑 topN 候选路径（与 90/bench 一致）
        esim = {ei: float(edge_vec[ei] @ qv) for ei in range(len(cand_edges))}
        pscore_base = {p: float(np.mean([esim[e] for e in p])) - 0.02 * (len(p) - 1)
                       for p in paths}
        top_paths = sorted(pscore_base.items(), key=lambda x: -x[1])[: args.scorer_topn]

        # 构造 top paths 的三元组（90 同款）
        tri_set = set()
        for p, _ in top_paths:
            if len(p) == 1:
                ei = p[0]
                ms = cand_edges[ei]["entity_set"]
                for s in ms:
                    if s not in seed_set:
                        continue
                    for m in ms:
                        if m != s:
                            tri_set.add((s, f"<hyperedge>{ei}", m))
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
        tri = sorted(tri_set)
        cand_name_list = sorted({x for tr in tri for x in (tr[0], tr[2])} |
                                set(seed_names))
        topics = link_topics(cand_name_list, text, qwords)

        for vname, v in variants.items():
            esc = defaultdict(float)
            if tri:
                feats, edge_of = [], []
                if v["struct"] == "khnn_local":
                    kf = khnn_local_features(tri, topics)
                    for h, rel, t in tri:
                        s = kf.get((h, rel, t))
                        if s is None:
                            continue
                        ei = int(rel.split("<hyperedge>")[1])
                        feats.append(np.concatenate([qv, nm[h], edge_vec[ei], nm[t], s]))
                        edge_of.append(ei)
                else:
                    dde = make_features(tri, topics, "dde")
                    for h, rel, t in tri:
                        if h not in dde or t not in dde:
                            continue
                        ei = int(rel.split("<hyperedge>")[1])
                        feats.append(np.concatenate([qv, nm[h], edge_vec[ei], nm[t],
                                                     dde[h], dde[t]]))
                        edge_of.append(ei)
                if feats:
                    X = np.stack(feats).astype(np.float32)
                    if X.shape[1] != v["dim"]:
                        raise RuntimeError(f"{vname} feature dim {X.shape[1]} != {v['dim']}")
                    vals = []
                    with torch.no_grad():
                        for i in range(0, len(X), 1024):
                            vals.extend(torch.sigmoid(v["model"](
                                torch.tensor(X[i:i + 1024], dtype=torch.float32))).numpy().tolist())
                    for ei, val in zip(edge_of, vals):
                        if val > esc[ei]:
                            esc[ei] = float(val)
            pscore = {p: float(np.mean([esc.get(e, 0.0) for e in p])) for p in paths}
            ranked = sorted(pscore.items(), key=lambda x: -x[1])

            # 选超边：最多 10 条，description token 累计 ≤ 3200
            sel_edges, seen_keys = [], set()
            rel_tok = 0
            for p, _ in ranked:
                for ei in p:
                    if len(sel_edges) >= args.max_hyperedges:
                        break
                    e = cand_edges[ei]
                    if e["key"] in seen_keys:
                        continue
                    nt = len(enc.encode(e["description"] or ""))
                    if sel_edges and rel_tok + nt > args.max_relation_tokens:
                        continue
                    seen_keys.add(e["key"])
                    sel_edges.append(e)
                    rel_tok += nt
                if len(sel_edges) >= args.max_hyperedges:
                    break
            if not sel_edges:
                sel_edges = cand_edges[: args.max_hyperedges]

            # 选实体：关联路径最高分，最多 10 个
            ent_score = defaultdict(lambda: -1.0)
            for p, ps in pscore.items():
                for ei in p:
                    for m in cand_edges[ei]["entity_set"]:
                        if ps > ent_score[m]:
                            ent_score[m] = ps
            all_names = []
            for e in sel_edges:
                for m in e["entity_set"]:
                    if m not in all_names:
                        all_names.append(m)
            for n in seed_names:
                if n not in all_names:
                    all_names.append(n)
            orig_pos = {n: i for i, n in enumerate(all_names)}
            all_names.sort(key=lambda n: (-ent_score[n], orig_pos[n]))
            sel_entities = []
            for n in all_names[: args.max_entities]:
                if n in ents_map:
                    sel_entities.append(ents_map[n])
                elif n in gverts:
                    vv = gverts[n]
                    sel_entities.append({
                        "entity_name": n,
                        "entity_type": vv.get("type") or "UNKNOWN",
                        "description": vv.get("description") or "",
                    })
                else:
                    sel_entities.append({"entity_name": n, "entity_type": "UNKNOWN",
                                         "description": ""})

            # 选 source：所选超边的 source_id → chunk，再补 builder text_units，累计 ≤ 3200 token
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

            st_deliv = {"sources": source_texts, "entities": sel_entities,
                        "hyperedges": sel_edges}
            ctx = format_capped(
                qid, q, st_deliv,
                f"HyperRAG graph_query 普通图 + 路径枚举 + {vname} 打分（patient graph）",
            )
            chunks = {"__ctx__": {"text": ctx, "section": f"hyperrag_path_{vname}",
                                  "note": f"hyperrag_path_{vname}"}}
            outs[vname].append({
                "id": qid, "patient_id": q.get("patient_id"), "question": q.get("question"),
                "choices": q.get("choices"), "answer": q.get("answer"),
                "category": q.get("category"), "num_notes": q.get("num_notes"),
                "chunks": chunks,
            })
            stats[vname].append({
                "id": qid, "chars": len(ctx), "n_entities": len(sel_entities),
                "n_hyperedges": len(sel_edges), "n_sources": len(source_texts),
                "n_paths": len(paths),
            })
        if qi % 20 == 0 or qi == len(ids):
            print(f"  [{qi}/{len(ids)}] {qid} paths={len(paths)} " + " ".join(
                f"{vn}={stats[vn][-1]['chars']}" for vn in variants), flush=True)

    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for vname in variants:
        fn = f"{args.prefix}_{vname}.json"
        p = out_dir / fn
        p.write_text(json.dumps(outs[vname], ensure_ascii=False, indent=1), encoding="utf-8")
        p.with_suffix(".stats.json").write_text(
            json.dumps(stats[vname], ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"已写 {p}（{len(outs[vname])} 题） chars={statistics.mean(s['chars'] for s in stats[vname]):.0f} "
              f"ent={statistics.mean(s['n_entities'] for s in stats[vname]):.1f} "
              f"edge={statistics.mean(s['n_hyperedges'] for s in stats[vname]):.1f} "
              f"src={statistics.mean(s['n_sources'] for s in stats[vname]):.1f} "
              f"paths={statistics.mean(s['n_paths'] for s in stats[vname]):.1f}", flush=True)


if __name__ == "__main__":
    main()
