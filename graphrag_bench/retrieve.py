"""Retrieval and context construction for GraphRAG-Bench medical.

Pipeline:
  1. Build candidate hyperedges from two keyword routes: low-level keywords
     retrieve entity seeds and high-level keywords retrieve top hyperedges.
  2. Enumerate paths inside the candidate set and rank them by the configured
     path scorer (DDE MLP or formula baseline).
  3. Order candidate chunks by path score, build relation statements from top
     paths, and apply sentence-level MMR for the delivered context.

Dataset identity, question count and all retrieval/budget parameters are CLI
arguments; output file names include dataset name and size.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import (  # noqa: E402
    BENCH_CACHE, CACHE_ROOT, OUTPUT_ROOT, GRAPHRAG_BENCH_ROOT, resolve,
)
from common.run_spec import add_dataset_args, output_file, validate_dataset_size  # noqa: E402

GRAPH_SEP = "<SEP>"
WORD = re.compile(r"[a-z0-9]+")
SENT_SPLIT = re.compile(r"(?<=[.。！？；!?;])\s+")


def toks(s: str) -> set[str]:
    return {w for w in WORD.findall((s or "").lower()) if len(w) >= 3 or w.isdigit()}


def split_sent(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text) if len(s.strip()) >= 20]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ids-file", default=str(OUTPUT_ROOT / "bench_cr_ids.json"))
    ap.add_argument("--subset", default="medical")
    ap.add_argument("--bench-root", default=str(GRAPHRAG_BENCH_ROOT))
    ap.add_argument("--graph-dir", default="", help="Default: caches/bench_<subset>")
    ap.add_argument("--kw-cache", default=str(OUTPUT_ROOT / "ll_hl_keywords.json"))
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--hl", type=int, default=20)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--cross-bonus", type=float, default=0.0,
                    help="Bonus for two-edge paths whose source chunks do not overlap")
    ap.add_argument("--cand-chunks", type=int, default=20)
    ap.add_argument("--chunk-score", choices=["max", "ranksum"], default="max",
                    help="Chunk ordering: max=best path score; ranksum=rank-weighted sum")
    ap.add_argument("--rank-decay", choices=["harmonic", "linear"], default="harmonic",
                    help="Weight curve for ranksum: harmonic=1/(r+1); linear=(K-r)/K")
    ap.add_argument("--rank-top", type=int, default=10,
                    help="Number of top paths used for ranksum/chain candidate pool")
    ap.add_argument("--pool", choices=["auto", "chain"], default="auto",
                    help="Candidate chunk pool: chain=chunks touched by top paths; auto=fill by score")
    ap.add_argument("--budget", type=int, default=30000)
    ap.add_argument("--total-budget", type=int, default=0,
                    help="Optional total character cap including relation statements; 0 disables")
    ap.add_argument("--order", choices=["rel_first", "body_first"], default="rel_first",
                    help="Delivery order: relation statements first or source body first")
    ap.add_argument("--lam", type=float, default=0.7)
    ap.add_argument("--rel-paths", type=int, default=10)
    ap.add_argument("--rel-chars", type=int, default=6000)
    ap.add_argument("--rel-evidence", type=int, default=0,
                    help="Number of supporting source sentences appended to each relation statement")
    ap.add_argument("--body-query", choices=["question", "kw", "question_kw"], default="question",
                    help="Query text used for sentence-level ranking")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--edge-filter", choices=["all", "binary"], default="all",
                    help="binary keeps only two-member hyperedges for the graph baseline comparison")
    ap.add_argument("--alias-expand", action="store_true",
                    help="Expand acronym seeds using an optional acronym map")
    ap.add_argument("--alias-top", type=int, default=2,
                    help="Number of seed entities added per acronym expansion")
    ap.add_argument("--no-keywords", action="store_true",
                    help="Ignore the keyword cache and use the question text for both routes")
    ap.add_argument("--rand-seed", type=int, default=0)
    ap.add_argument("--scorer", default="", help="Trained DDE scorer checkpoint used with --rank mlp")
    ap.add_argument("--scorer-struct", choices=["dde"], default="dde")
    ap.add_argument("--scorer-topn", type=int, default=200,
                    help="Rescore the top N formula paths with the trained scorer")
    ap.add_argument("--rank", choices=["ours", "hr", "random", "mlp"], default="ours",
                    help="Path ranking mode: formula, arity/weight baseline, random, or DDE MLP")
    ap.add_argument("--out", default="", help="Output JSON path (default includes dataset identity)")
    add_dataset_args(ap)
    args = ap.parse_args()

    from common.embedder import Embedder

    gdir = Path(args.graph_dir) if args.graph_dir else (BENCH_CACHE if args.subset == "medical" else CACHE_ROOT / f"bench_{args.subset}")
    G = json.loads((gdir / "graph.json").read_text(encoding="utf-8"))
    chunks = json.loads((gdir / "chunks.json").read_text(encoding="utf-8"))
    cids = list(chunks)
    names = list(G["vertices"])
    name2idx = {n: i for i, n in enumerate(names)}
    edges = G["hyperedges"]
    if args.edge_filter == "binary":
        # Keep only two-member hyperedges on the same graph storage.
        n_all = len(edges)
        edges = [e for e in edges if len(e.get("members") or []) == 2]
        print(f"边过滤：二元超边 {len(edges)}/{n_all} 条", flush=True)
    members = [[name2idx[m] for m in (e.get("members") or []) if m in name2idx] for e in edges]
    ech = [[c for c in (e.get("source_id") or "").split(GRAPH_SEP) if c in chunks] for e in edges]
    echs = [set(x) for x in ech]
    inc = defaultdict(list)
    for ei, ms in enumerate(members):
        for j in ms:
            inc[j].append(ei)

    bench_root = Path(args.bench_root)
    qs = {q["id"]: q for q in json.loads(
        (bench_root / "Datasets" / "Questions" / f"{args.subset}_questions.json").read_text())}
    ids_raw = [x["id"] for x in json.loads(resolve(args.ids_file).read_text(encoding="utf-8"))]
    validate_dataset_size(args, len(ids_raw), "IDs in ids file")
    ids = [i for i in ids_raw if i in qs]
    kws = json.loads(resolve(args.kw_cache).read_text(encoding="utf-8"))

    emb = Embedder(device=args.device, batch_size=32)

    sent_text, sent_chunk = [], []
    owner: dict[str, list[int]] = defaultdict(list)
    for c in cids:
        for s in split_sent(chunks[c]):
            owner[c].append(len(sent_text))
            sent_text.append(s)
            sent_chunk.append(c)
    print(f"句级索引 {len(sent_text)} 句", flush=True)
    SM = emb.encode(sent_text)
    SM /= np.clip(np.linalg.norm(SM, axis=1, keepdims=True), 1e-9, None)

    alias_map, alias_top = {}, args.alias_top
    if args.alias_expand:
        ap_ = resolve("outputs/acronym_map.json")
        alias_map = json.loads(ap_.read_text(encoding="utf-8")) if ap_.exists() else {}
        name_mat = emb.encode(names)
        name_mat /= np.clip(np.linalg.norm(name_mat, axis=1, keepdims=True), 1e-9, None)
        print(f"缩写扩展：{len(alias_map)} 个缩写", flush=True)

    ent_mat = emb.encode([n + " " + (G["vertices"][n].get("description") or "")[:160]
                          for n in names])
    ent_mat /= np.clip(np.linalg.norm(ent_mat, axis=1, keepdims=True), 1e-9, None)
    etext = [(e.get("keywords") or "") + ". " + (e.get("description") or "") for e in edges]
    edge_mat = emb.encode(etext)
    edge_mat /= np.clip(np.linalg.norm(edge_mat, axis=1, keepdims=True), 1e-9, None)

    smodel = nm = rm = None
    link_topics = lambda text, qwords, keep_max=8: []
    if args.scorer:
        import torch
        import torch.nn as nn
        from common.struct_features import make_features

        class _MLP(nn.Module):
            def __init__(self, din, hid=256):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(din, hid), nn.ReLU(), nn.Linear(hid, 1))

            def forward(self, x):
                return self.net(x).squeeze(-1)

        ck = torch.load(resolve(args.scorer), map_location="cpu")
        smodel = _MLP(ck["dim"])
        smodel.load_state_dict(ck["state"])
        smodel.eval()
        z = np.load(gdir / "emb15_graph.npz", allow_pickle=True)
        nm = z["nm"] / np.clip(np.linalg.norm(z["nm"], axis=1, keepdims=True), 1e-9, None)
        rm = z["rm"] / np.clip(np.linalg.norm(z["rm"], axis=1, keepdims=True), 1e-9, None)
        low = {n: n.lower() for n in names}
        _stop = {"the", "and", "for", "with", "from", "that", "this", "were", "was", "are",
                 "his", "her", "its", "their", "what", "which", "who", "whom", "when",
                 "where", "how", "did", "does", "has", "have", "had", "one", "two", "also",
                 "into", "over", "can", "may", "should", "would", "why", "not"}
        _toks = {n: [w for w in re.findall(r"[a-z]+", low[n]) if len(w) >= 3 and w not in _stop]
                 for n in names}

        def link_topics(text, qwords, keep_max=8):
            scored = []
            for n in names:
                ln = low[n]
                if len(ln) >= 6 and re.search(r"(?<![a-z0-9])" + re.escape(ln) + r"(?![a-z0-9])", text):
                    scored.append((2.0, len(ln), n))
                    continue
                ts = _toks[n]
                if not ts:
                    continue
                hit = sum(1 for w in ts if w in qwords)
                if hit and hit / len(ts) >= 0.5:
                    scored.append((hit / len(ts), len(ln), n))
            scored.sort(reverse=True)
            keep = []
            for _, _, n in scored:
                if any(low[n] in low[o] or low[o] in low[n] for o in keep):
                    continue
                keep.append(n)
                if len(keep) >= keep_max:
                    break
            return keep

    def vec(t):
        v = emb.encode_one(t)
        return v / max(float(np.linalg.norm(v)), 1e-9)

    out = []
    for n, qid in enumerate(ids, 1):
        q = qs[qid]
        qv = vec(q["question"])
        k = {} if args.no_keywords else (kws.get(qid) or {})
        ll = ", ".join(k.get("ll") or []) or q["question"]
        hl = ", ".join(k.get("hl") or []) or q["question"]
        if args.body_query == "question":
            qv_body = qv
        elif args.body_query == "kw":
            qv_body = vec(f"{ll} . {hl}")
        else:
            qv_body = vec(f"{q['question']} . {ll} . {hl}")
        seeds = [int(i) for i in np.argsort(-(ent_mat @ vec(ll)))[:args.seeds]]
        if alias_map:
            import re as _re
            txt = (q["question"] or "") + " " + ll
            acs = [a for a in alias_map if _re.search(rf"\b{_re.escape(a)}\b", txt)]
            for ac in acs:
                for exp in alias_map[ac][:1]:
                    ev = vec(exp)
                    for j in np.argsort(-(name_mat @ ev))[:alias_top]:
                        j = int(j)
                        if j not in seeds:
                            seeds.append(j)
        cand, seen = [], set()
        for s in seeds:
            for e in inc.get(s, []):
                if e not in seen:
                    seen.add(e)
                    cand.append(e)
        for e in np.argsort(-(edge_mat @ vec(hl)))[:args.hl]:
            e = int(e)
            if e not in seen:
                seen.add(e)
                cand.append(e)
        cset = set(cand)
        esim = edge_mat @ qv

        if args.rank == "hr":
            # Arity/weight ordering baseline: keep candidate set and delivery unchanged.
            def _w(ei):
                w = edges[ei].get("weight")
                try:
                    return float(w)
                except (TypeError, ValueError):
                    return 0.0

            order = sorted(cand, key=lambda ei: (len(members[ei]), _w(ei)), reverse=True)
            pscore = {(ei,): float(len(order) - i) for i, ei in enumerate(order)}
            paths = []
        else:
            paths = []
            for s in seeds:
                for e1 in inc.get(s, []):
                    if e1 not in cset:
                        continue
                    paths.append((e1,))
                    for m in members[e1]:
                        for e2 in inc.get(m, []):
                            if e2 in cset and e2 != e1:
                                paths.append((e1, e2))
            paths = list(dict.fromkeys(paths))
            # 跨块奖励：二跳路径两端超边的来源块不相交时加分
            cb = {p: (args.cross_bonus if (len(p) == 2 and not (echs[p[0]] & echs[p[1]])) else 0.0)
                  for p in paths}
            pscore = {p: float(esim[list(p)].mean()) - args.tau * (len(p) - 1) + cb[p]
                      for p in paths}
            covered = {e for p in paths for e in p}
            for e in cand:
                if e not in covered:
                    pscore[(e,)] = float(esim[e])

        if args.rank == "mlp" and smodel is not None:
            # 用训练打分器给「种子→超边→成员」三元组打分，路径分 = 路径上各边最高分的均值。
            # 只对公式分最高的前 N 条路径构造特征，控制开销。
            N = min(args.scorer_topn, len(pscore))
            seedset = set(seeds)
            tri = set()
            for p, _ in sorted(pscore.items(), key=lambda x: -x[1])[:N]:
                if len(p) == 1:
                    e = p[0]
                    ms = members[e]
                    for s in ms:
                        if s not in seedset:
                            continue
                        for m in ms:
                            if m != s:
                                tri.add((names[s], f"<hyperedge>{e}", names[m]))
                else:
                    e1, e2 = p
                    m2 = set(members[e2])
                    shared = [m for m in members[e1] if m in m2]
                    for s in members[e1]:
                        if s not in seedset:
                            continue
                        for m in shared:
                            if m != s:
                                tri.add((names[s], f"<hyperedge>{e1}", names[m]))
                            for t in members[e2]:
                                if t != m:
                                    tri.add((names[m], f"<hyperedge>{e2}", names[t]))
            tri = sorted(tri)
            kw = kws.get(qid) or {}
            text = (q["question"] + " " + ", ".join(kw.get("ll") or [])).lower()
            qwords = set(re.findall(r"[a-z]+", text))
            topics = link_topics(text, qwords)
            feats, edge_of = [], []
            dde = make_features(tri, topics, "dde")
            for h, r, t in tri:
                if h not in dde or t not in dde:
                    continue
                ei = int(r.split("<hyperedge>")[1])
                feats.append(np.concatenate([qv, nm[name2idx[h]], rm[ei],
                                             nm[name2idx[t]], dde[h], dde[t]]))
                edge_of.append(ei)
            esc: dict[int, float] = defaultdict(float)
            if feats:
                import torch
                with torch.no_grad():
                    vals = torch.sigmoid(smodel(
                        torch.tensor(np.stack(feats), dtype=torch.float32))).numpy().tolist()
                for e, v in zip(edge_of, vals):
                    if v > esc[e]:
                        esc[e] = float(v)
            pscore = {p: float(np.mean([esc.get(e, 0.0) for e in p])) for p in pscore}
            ev = list(esc.values()) or [0.0]
            print(f"  打分器重排路径 {N} 条 / 三元组 {len(tri)} / 边 {len(esc)} 条 "
                  f"分数 {min(ev):.3f}–{max(ev):.3f} 均值 {sum(ev)/len(ev):.3f}", flush=True)

        if args.rank == "random":
            # 随机排序器对照：候选集、路径枚举、交付构造全部不变，只把路径分数换成随机数
            rng = np.random.default_rng(args.rand_seed)
            pscore = {p: float(rng.random()) for p in pscore}

        ranked = sorted(pscore.items(), key=lambda x: -x[1])
        best: dict[str, float] = {}
        for p, v in ranked:
            for e in p:
                for c in ech[e]:
                    if v > best.get(c, -1e9):
                        best[c] = v

        if args.chunk_score == "ranksum" or args.pool == "chain":
            # 按链的排名加权求和：名次越前权重越大。一条块被越多高排名链触及得分越高，
            # 而不是只取它所在最好那条链的分数（max 会让块分数退化成"最好一条链"）。
            top = ranked[:args.rank_top]
            weights = []
            for r in range(len(top)):
                weights.append(1.0 / (r + 1) if args.rank_decay == "harmonic"
                               else (len(top) - r) / max(len(top), 1))
            csum: dict[str, float] = {}
            for (p, _), wt in zip(top, weights):
                for e in p:
                    for c in ech[e]:
                        csum[c] = csum.get(c, 0.0) + wt
            cand_chunks = sorted(csum, key=lambda c: -csum[c])[:args.cand_chunks]
            if args.pool == "auto":
                for c in sorted(best, key=lambda c: -best[c]):
                    if len(cand_chunks) >= args.cand_chunks:
                        break
                    if c not in csum:
                        cand_chunks.append(c)
        else:
            cand_chunks = sorted(best, key=lambda c: -best[c])[:args.cand_chunks]

        rel, seen_r, seen_s, budget = [], set(), set(), args.rel_chars
        for p, _ in sorted(pscore.items(), key=lambda x: -x[1])[:args.rel_paths]:
            for e in p:
                key = tuple(sorted(edges[e].get("members") or []))
                if key in seen_r:
                    continue
                seen_r.add(key)
                kw = (edges[e].get("keywords") or "").strip().replace("<SEP>", " / ")
                de = (edges[e].get("description") or "").strip()
                line = f"- [{kw}] {de}"
                if args.rel_evidence > 0 and ech[e]:
                    # 从这条超边自己的块里挑原句，附在概括后面。
                    # 只按问题相似度会选到标题/无关句（"What is ...?"），
                    # 所以要求同时贴近这条关系陈述本身，并过滤标题式短句。
                    cand_s = [i for c in ech[e] for i in owner.get(c, [])]
                    cand_s = [i for i in cand_s
                              if len(sent_text[i]) >= 50
                              and not sent_text[i].rstrip().endswith("?")
                              and not sent_text[i].rstrip().endswith(":")]
                    if cand_s:
                        dv = vec(de) if de else qv
                        sims = 0.5 * (SM[cand_s] @ qv) + 0.5 * (SM[cand_s] @ dv)
                        taken = 0
                        for j in np.argsort(-sims):
                            s = sent_text[cand_s[int(j)]].strip()
                            if s in seen_s:
                                continue
                            seen_s.add(s)
                            if len(s) > 220:
                                s = s[:220] + "…"
                            line += f" | 原文: {s}"
                            taken += 1
                            if taken >= args.rel_evidence:
                                break
                cap = 560 if args.rel_evidence > 0 else 400
                if len(line) > cap:
                    line = line[:cap] + "…"
                if budget - len(line) < 0:
                    break
                budget -= len(line)
                rel.append(line)
            if budget <= 0:
                break
        rel_text = ("【实体关系】\n" + "\n".join(rel)) if rel else ""

        sent_budget = args.budget
        if args.total_budget > 0:
            # 关系陈述 + 两个小标题 + 分隔空行都要算进总长，剩下的才是句子预算
            overhead = len("【原文片段】\n") + len(rel_text) + 2
            sent_budget = max(2000, min(args.budget, args.total_budget - overhead))

        idxs = [i for c in cand_chunks for i in owner.get(c, [])]
        ctx_body = ""
        if idxs:
            R = SM[idxs]
            r = R @ qv_body
            L = np.array([len(sent_text[i]) for i in idxs], dtype=np.int32)
            chosen, sel_max = [], np.full(len(idxs), -1.0)
            avail = np.ones(len(idxs), dtype=bool)
            used = 0
            # 句子之间用 \n 连接，也要计入总字符；只在限总长时统计，
            # 避免改变默认（total_budget=0）路径的行为
            nl = 1 if args.total_budget > 0 else 0
            while used < sent_budget:
                sc = args.lam * r - (1 - args.lam) * sel_max
                sc[~avail] = -1e9
                j = int(np.argmax(sc))
                if sc[j] <= -1e8:
                    break
                if used + L[j] + nl > sent_budget:
                    avail[j] = False
                    continue
                chosen.append(j)
                used += int(L[j]) + nl
                avail[j] = False
                sel_max = np.maximum(sel_max, R @ R[j])
            ctx_body = "\n".join(sent_text[idxs[j]] for j in chosen)

        body_text = ("【原文片段】\n" + ctx_body) if ctx_body else ""
        if args.order == "body_first":
            ctx = (body_text + "\n\n" + rel_text) if (body_text and rel_text) else (body_text or rel_text)
        else:
            # Add section headings when relation statements exist
            ctx = (rel_text + "\n\n" + body_text) if rel else ctx_body

        out.append(dict(id=qid, question=q["question"], context=ctx,
                        evidence=q.get("evidence", ""), question_type=q["question_type"],
                        ground_truth=q.get("answer"), picked_ids=cand_chunks))
        print(f"  [{n}/{len(ids)}] {qid} 候选边 {len(cand)} 路径 {len(paths)} "
              f"块 {len(cand_chunks)} ctx {len(ctx)}", flush=True)

    p = resolve(args.out) if args.out else output_file(OUTPUT_ROOT / "graphrag_bench", args, "retrieval")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {p}（{len(out)} 题）")


if __name__ == "__main__":
    main()
