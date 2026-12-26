"""在医学图（GraphRAG-Bench medical）上同域训练 HyperRetriever 式打分器。

动机：论文的闭域实验是**每个 domain 单独训练**（HyperRetriever/README Step 3），
我们之前只做了 MuSiQue→医学的零样本迁移，结果不能用来判断他们在闭域的结论。
本脚本补上同域训练，回答“跨域差距是不是主要原因”。

训练样本构造与 06_hard_neg 同构：
  · 主题实体：图实体名在 问题 + LL 关键词 里逐字出现（或词重叠 ≥0.5）
  · 金标实体：answer + evidence 文本里逐字出现的图实体名
  · 从主题实体 3 跳展开出候选池，池内 topic→金标 的最短路三元组为正样本
  · 负样本取池内非路径三元组，优先与正样本共享端点的“难”负样本
  · 特征 [q ‖ ent(h) ‖ hyperedge ‖ ent(t) ‖ DDE(h) ‖ DDE(t)]，与训练/推理一致

划分：CR 509 题内部按随机种子切 300 训 / 209 测（题型分布一致）。

用法：
    PYTHONHASHSEED=0 python experiments/hyperretriever_transfer/17_train_medical.py
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import (  # noqa: E402
    BENCH_CACHE, CACHE_ROOT, OUTPUT_ROOT, MODEL_ROOT,
    GRAPHRAG_BENCH_ROOT, resolve,
)
from common.struct_features import make_features, khnn_triplet_features, khnn_local_features  # noqa: E402
HID = 3


class MLP(nn.Module):
    def __init__(self, din, hid=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(din, hid), nn.ReLU(), nn.Linear(hid, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def dde_features(triplets, topics, hops=HID):
    ents = sorted({h for h, _, _ in triplets} | {t for _, _, t in triplets})
    idx = {e: i for i, e in enumerate(ents)}
    n = len(ents)
    x = np.zeros((n, 1), dtype=np.float32)
    for e in topics:
        if e in idx:
            x[idx[e], 0] = 1.0
    feats, cur = [x], x
    for _ in range(hops):
        nf, nb = np.zeros_like(cur), np.zeros_like(cur)
        df, db = np.zeros((n, 1)), np.zeros((n, 1))
        for h, r, t in triplets:
            nf[idx[t]] += cur[idx[h]]
            df[idx[t]] += 1
            nb[idx[h]] += cur[idx[t]]
            db[idx[h]] += 1
        cur = np.concatenate([nf / np.clip(df, 1, None), nb / np.clip(db, 1, None)], axis=1)
        feats.append(cur)
    ef = np.concatenate(feats, axis=1)
    return {e: ef[i] for e, i in idx.items()}


def gold_entities(names, text):
    t = " " + (text or "").lower() + " "
    out = set()
    for n in names:
        if len(n) < 4:
            continue
        if re.search(r"(?<![a-z0-9])" + re.escape(n.lower()) + r"(?![a-z0-9])", t):
            out.add(n)
    return out


def link_topics(names, low, toks, text, qwords, keep_max=8):
    scored = []
    for n in names:
        ln = low[n]
        if len(ln) >= 6 and re.search(r"(?<![a-z0-9])" + re.escape(ln) + r"(?![a-z0-9])", text):
            scored.append((2.0, len(ln), n))
            continue
        ts = toks[n]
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default=str(BENCH_CACHE / "graph.json"))
    ap.add_argument("--qfile", default=str(GRAPHRAG_BENCH_ROOT / "Datasets" / "Questions" / "medical_questions.json"))
    ap.add_argument("--all-ids", default=str(OUTPUT_ROOT / "bench_cr_all509_ids.json"))
    ap.add_argument("--kw-cache", default=str(OUTPUT_ROOT / "ll_hl_keywords.json"))
    ap.add_argument("--model-out", default=str(MODEL_ROOT / "model_medical.pt"))
    ap.add_argument("--split-out", default=str(OUTPUT_ROOT / "bench_split_cr.json"))
    ap.add_argument("--emb-cache", default="", help="default: <graph_dir>/emb15_<graph_stem>.npz")
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--max-edges", type=int, default=400)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--all-targets", action="store_true", default=True,
                    help="正样本取到所有非话题金标的路径（含 2 跳），而不是最近一个")
    ap.add_argument("--no-all-targets", dest="all_targets", action="store_false")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--struct", choices=["dde", "k2", "khnn", "khnn_local"], default="dde",
                    help="结构编码：dde=原传播特征；k2=二元组三标签占比；khnn=手工 pair 统计")
    ap.add_argument("--chain-pairs", default="",
                    help="LLM/人工链实体对 json（61 输出的 *_trainable.json）；给了就用链对当正样本，没有则回退最短路")
    ap.add_argument("--pos-mode", choices=["shortest", "chain_strict", "chain_inpool"], default="shortest",
                    help="正样本口径：shortest=原最短路；chain_strict=只用链上且图里存在的边，无链的题不进训练")
    ap.add_argument("--cross-neg", type=int, default=0,
                    help="每题额外采样的跨问题负样本边数（池内是别题正样本、本题负样本的边）")
    ap.add_argument("--cross-same-hop", action="store_true",
                    help="跨问题负样本只取与正路径同跳数的边")
    args = ap.parse_args()

    from common.embedder import Embedder

    G = json.loads(resolve(args.graph).read_text(encoding="utf-8"))
    V, E = G["vertices"], G["hyperedges"]
    names = list(V)
    chain_map = {}
    if args.chain_pairs:
        for _r in json.loads(resolve(args.chain_pairs).read_text(encoding="utf-8")):
            chain_map[_r["id"]] = _r.get("pairs") or []
    low = {n: n.lower() for n in names}
    n2i = {n: i for i, n in enumerate(names)}
    members = [[m for m in (e.get("members") or []) if m in V] for e in E]
    adj = defaultdict(list)
    ent2edge = defaultdict(set)
    for i, ms in enumerate(members):
        h = f"<hyperedge>{i}"
        for m in ms:
            adj[m].append(h)
            ent2edge[m].add(i)

    qs = {q["id"]: q for q in json.loads(resolve(args.qfile).read_text(encoding="utf-8"))}
    ids = [x["id"] for x in json.loads(resolve(args.all_ids).read_text(encoding="utf-8"))]
    kws = json.loads(resolve(args.kw_cache).read_text(encoding="utf-8"))

    # ---- 划分（固定种子，可复现）----
    rng = random.Random(args.seed)
    order = sorted(ids)
    rng.shuffle(order)
    train_ids, test_ids = order[: args.n_train], order[args.n_train:]
    sp = resolve(args.split_out)
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps({"seed": args.seed, "train": train_ids, "test": test_ids},
                             ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"训练 {len(train_ids)} 题 / 测试 {len(test_ids)} 题（已写 {sp}）", flush=True)

    emb = Embedder(device=args.device, batch_size=64)
    gpath = resolve(args.graph)
    emb_cache = resolve(args.emb_cache) if args.emb_cache else (gpath.parent / f"emb15_{gpath.stem}.npz")
    z = np.load(emb_cache, allow_pickle=True)
    if str(z["key"]) != f"{gpath.stat().st_mtime_ns}:{gpath.stat().st_size}":
        raise SystemExit("图向量缓存与当前图不匹配")
    nm, rm = z["nm"], z["rm"]
    nm = nm / np.clip(np.linalg.norm(nm, axis=1, keepdims=True), 1e-9, None)
    rm = rm / np.clip(np.linalg.norm(rm, axis=1, keepdims=True), 1e-9, None)

    STOPW = {"the", "and", "for", "with", "from", "that", "this", "were", "was", "are",
             "his", "her", "its", "their", "what", "which", "who", "whom", "when",
             "where", "how", "did", "does", "has", "have", "had", "one", "two", "also",
             "into", "over", "can", "may", "should", "would", "why", "not"}
    toks = {n: [w for w in re.findall(r"[a-z]+", low[n]) if len(w) >= 3 and w not in STOPW]
            for n in names}

    def shortest_path(triplets, topics, targets, first_only=True):
        """主题实体 → 非话题金标实体的最短路（展开出的三元组子图上）。

        话题本身经常也是金标（96% 的题），如果把它当终点，最短路长度 0，
        训练样本全是空路径。所以终点必须是 gold − topics。
        first_only=False 时返回**所有**可达目标的路径并集，这样 2 跳金标
        （约占金标实体的 36%）也会进入正样本，而不是被最近那一个 1 跳目标吃掉。"""
        fwd = defaultdict(list)
        for tr in triplets:
            fwd[tr[0]].append((tr[2], tr))
        prev = {}
        dq = deque()
        for t in topics:
            if t in fwd:
                prev[t] = None
                dq.append(t)
        found = {}
        while dq:
            u = dq.popleft()
            if u in targets:
                path = []
                cur = u
                while prev[cur] is not None:
                    pu, tr = prev[cur]
                    path.append(tr)
                    cur = pu
                found[u] = path[::-1]
                if first_only:
                    return found[u]
            for v, tr in fwd.get(u, []):
                if v in prev:
                    continue
                prev[v] = (u, tr)
                dq.append(v)
        if first_only:
            return None
        out = list(dict.fromkeys(tr for p_ in found.values() for tr in p_))
        return out or None

    def build_pool(qid):
        q = qs[qid]
        kw = kws.get(qid) or {}
        text = (q["question"] + " " + ", ".join(kw.get("ll") or [])).lower()
        qwords = set(re.findall(r"[a-z]+", text))
        topics = link_topics(names, low, toks, text, qwords)
        gold = gold_entities(names, q.get("answer", "") + " " + q.get("evidence", ""))
        if not topics or not gold:
            return None
        used_e, triplets, frontier, visited = set(), [], set(topics), set(topics)
        hop = {t: 0 for t in topics}
        for _h in range(1, args.hops + 1):
            nxt = set()
            for ent in sorted(frontier):
                for h in adj.get(ent, []):
                    ei = int(h.split("<hyperedge>")[1])
                    if ei in used_e:
                        continue
                    used_e.add(ei)
                    for m in members[ei]:
                        if m == ent:
                            continue
                        triplets.append((ent, h, m))
                        if m not in visited:
                            nxt.add(m)
                            hop.setdefault(m, _h)
                    if len(used_e) >= args.max_edges:
                        break
                if len(used_e) >= args.max_edges:
                    break
            visited |= nxt
            frontier = nxt
            if len(used_e) >= args.max_edges:
                break
        triplets = list(dict.fromkeys(triplets))
        targets = gold - set(topics)
        path = shortest_path(triplets, topics, targets, first_only=not args.all_targets)
        return topics, gold, triplets, path, hop

    cross_cache, pos_index = {}, defaultdict(set)
    if args.cross_neg > 0:
        for qid in train_ids:
            r = build_pool(qid)
            if not r:
                continue
            _topics, _gold, trips_q, path_q, hop_q = r
            if not path_q:
                continue
            pos_e = {int(tr[1].split("<hyperedge>")[1]) for tr in path_q}
            ehop = {e: min(hop_q.get(m, 4) for m in members[e])
                    for e in {int(tr[1].split("<hyperedge>")[1]) for tr in trips_q}}
            cross_cache[qid] = (trips_q, pos_e, ehop, _gold)
            for e in pos_e:
                pos_index[e].add(qid)
        print(f"跨问题负样本：{len(cross_cache)} 题有池，正边索引 {len(pos_index)}", flush=True)

    X, y, used_q = [], [], 0
    n_target_empty = n_no_path = 0
    for n, qid in enumerate(train_ids, 1):
        if n % 50 == 0:
            print(f"  [{n}/{len(train_ids)}] 可用题 {used_q} 三元组 {len(X)}", flush=True)
        q = qs[qid]
        gold = gold_entities(names, q.get("answer", "") + " " + q.get("evidence", ""))
        kw = kws.get(qid) or {}
        text = (q["question"] + " " + ", ".join(kw.get("ll") or [])).lower()
        qwords = set(re.findall(r"[a-z]+", text))
        topics = link_topics(names, low, toks, text, qwords)
        if not topics or not gold:
            continue

        used_e, triplets, frontier, visited = set(), [], set(topics), set(topics)
        for _h in range(1, args.hops + 1):
            nxt = set()
            for ent in sorted(frontier):
                for h in adj.get(ent, []):
                    ei = int(h.split("<hyperedge>")[1])
                    if ei in used_e:
                        continue
                    used_e.add(ei)
                    for m in members[ei]:
                        if m == ent:
                            continue
                        triplets.append((ent, h, m))
                        if m not in visited:
                            nxt.add(m)
                    if len(used_e) >= args.max_edges:
                        break
                if len(used_e) >= args.max_edges:
                    break
            visited |= nxt
            frontier = nxt
            if len(used_e) >= args.max_edges:
                break
        triplets = list(dict.fromkeys(triplets))
        if args.pos_mode in ("chain_strict", "chain_inpool"):
            # 只用链上且图里存在的边；没有链的题不进训练，不用最短路替代
            path = None
            if qid in chain_map:
                trip_set = set(triplets)
                cp = []
                for pr in chain_map[qid]:
                    h, t = pr["head"], pr["tail"]
                    for ei in (ent2edge.get(h, set()) & ent2edge.get(t, set())):
                        tr = (h, f"<hyperedge>{ei}", t)
                        if args.pos_mode == "chain_strict" or tr in trip_set:
                            cp.append(tr)
                path = list(dict.fromkeys(cp)) or None
            if not path:
                n_no_path += 1
                continue
            trip_set = set(triplets)
            triplets = triplets + [x for x in path if x not in trip_set]
        else:
            targets = gold - set(topics)
            if not targets:
                n_target_empty += 1
                continue
            path = None
            if qid in chain_map:
                trip_set = set(triplets)
                cp = []
                for pr in chain_map[qid]:
                    h, t = pr["head"], pr["tail"]
                    for ei in (ent2edge.get(h, set()) & ent2edge.get(t, set())):
                        tr = (h, f"<hyperedge>{ei}", t)
                        if tr in trip_set:
                            cp.append(tr)
                path = list(dict.fromkeys(cp)) or None
            if not path:
                path = shortest_path(triplets, topics, targets, first_only=not args.all_targets)
            if not path:
                n_no_path += 1
                continue
        used_q += 1
        pset = set(path)
        pos_ents = {x for t in path for x in (t[0], t[2])}
        hard = [t for t in triplets if t not in pset and (t[0] in pos_ents or t[2] in pos_ents)]
        easy = [t for t in triplets if t not in pset and t not in set(hard)]
        rng.shuffle(hard)
        rng.shuffle(easy)
        neg = (hard + easy)[: max(len(path) * 3, 4)]

        if args.cross_neg > 0 and qid in cross_cache:
            trips_q, pos_e, ehop, gold_q = cross_cache[qid]
            hops_pos = {ehop[e] for e in pos_e if e in ehop}
            cand = []
            for e, h in ehop.items():
                if e in pos_e:
                    continue
                if args.cross_same_hop and h not in hops_pos:
                    continue
                if gold_q & {m for m in members[e]}:
                    continue
                if not (pos_index.get(e, set()) - {qid}):
                    continue
                cand.append(e)
            rng.shuffle(cand)
            cross = []
            for e in cand[: args.cross_neg]:
                cross += [tr for tr in trips_q
                          if int(tr[1].split("<hyperedge>")[1]) == e and tr not in pset]
            neg = list(dict.fromkeys(neg + cross))

        qv = emb.encode_one(q["question"])
        qv = qv / max(float(np.linalg.norm(qv)), 1e-9)
        if args.struct in ("khnn", "khnn_local"):
            kf = (khnn_local_features(triplets, topics) if args.struct == "khnn_local"
                  else khnn_triplet_features(triplets))
            for lab, lst in ((1, path), (0, neg)):
                for h, r, t in lst:
                    s = kf.get((h, r, t))
                    if s is None:
                        continue
                    X.append(np.concatenate([qv, nm[n2i[h]], rm[int(r.split("<hyperedge>")[1])],
                                             nm[n2i[t]], s]))
                    y.append(lab)
        else:
            dde = make_features(triplets, topics, args.struct)
            for lab, lst in ((1, path), (0, neg)):
                for h, r, t in lst:
                    if h not in dde or t not in dde:
                        continue
                    X.append(np.concatenate([qv, nm[n2i[h]], rm[int(r.split("<hyperedge>")[1])],
                                             nm[n2i[t]], dde[h], dde[t]]))
                    y.append(lab)
        if n % 50 == 0:
            print(f"  [{n}/{len(train_ids)}] 可用题 {used_q} 三元组 {len(X)}", flush=True)

    X = np.stack(X)
    y = np.array(y, np.float32)
    print(f"训练三元组 {len(X)}（正 {int(y.sum())}），来自 {used_q} 题；"
          f"无新目标 {n_target_empty} 题、目标不可达 {n_no_path} 题", flush=True)

    model = MLP(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    for ep in range(args.epochs):
        model.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 32):
            b = perm[i:i + 32]
            opt.zero_grad()
            lossf(model(Xt[b]), yt[b]).backward()
            opt.step()
        if (ep + 1) % 20 == 0:
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(model(Xt))
                acc = ((p > 0.5).float() == yt).float().mean().item()
            print(f"  epoch {ep+1} loss {lossf(model(Xt), yt).item():.4f} acc {acc:.3f}",
                  flush=True)

    mo = resolve(args.model_out)
    mo.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(dim=X.shape[1], state=model.state_dict(), n=len(X),
                    train_ids=train_ids), mo)
    print(f"已写 {mo}")


if __name__ == "__main__":
    main()
