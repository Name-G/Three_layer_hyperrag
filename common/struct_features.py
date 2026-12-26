"""打分器的结构编码：DDE（现行）与 k=2 二元组标签（KGWL k-GWL 口径）。

k=2 版本按 KGWL 的 2-tuple 初始化思路，但把“诱导子超图的同构类型”简化成三种：
  一对实体 (u,v) 的标签 = 0 若没有共同超边；1 若恰好共享 1 条；2 若共享 ≥2 条。
每个实体的结构特征 = 它与局部实体集里其他实体在三种标签上的占比
（全部实体一组、话题实体一组，共 6 维）。不引入第四种标签，不做颜色迭代。

用法：
    from struct_features import make_features
    feats = make_features(triplets, topics, mode="k2")   # {entity: np.array}
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

HID = 3


def dde_features(triplets, topics, hops=HID):
    """原结构编码：话题指示沿三元组传播（宽度每跳翻倍，3 跳 15 维）。"""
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


def k2_features(triplets, topics):
    """k=2 二元组标签 → 每个实体 6 维结构特征。

    标签：共享超边数 0 / 1 / ≥2。
    特征：[f0,f1,f2]（与全部伙伴） + [f0,f1,f2]（与话题伙伴）。
    """
    ents = sorted({h for h, _, _ in triplets} | {t for _, _, t in triplets})
    eset = set(ents)
    topic_set = {t for t in topics if t in eset}

    # 超边 → 成员（局部）
    edge_members = defaultdict(set)
    for h, r, t in triplets:
        eid = r.split("<hyperedge>")[1]
        edge_members[eid].add(h)
        edge_members[eid].add(t)

    # 实体对 → 共同超边数
    common = defaultdict(int)
    for ms in edge_members.values():
        ms = sorted(ms)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                common[(ms[i], ms[j])] += 1

    def label(c):
        return 0 if c == 0 else (1 if c == 1 else 2)

    out = {}
    for e in ents:
        n_all = len(ents) - 1
        # 伙伴 = 局部实体集里除自己外的所有实体（包括没有共同超边的，标签为 0）
        cnt_all = [0, 0, 0]
        for u in ents:
            if u == e:
                continue
            c = common.get((e, u), common.get((u, e), 0))
            cnt_all[label(c)] += 1
        fa = [x / n_all for x in cnt_all] if n_all else [0.0, 0.0, 0.0]

        # 话题伙伴：只统计话题实体
        n_top = len(topic_set - {e})
        ft = [0.0, 0.0, 0.0]
        if n_top:
            cnt_top = [0, 0, 0]
            for u in topic_set:
                if u == e:
                    continue
                c = common.get((e, u), common.get((u, e), 0))
                cnt_top[label(c)] += 1
            ft = [x / n_top for x in cnt_top]
        out[e] = np.array(fa + ft, dtype=np.float32)
    return out


def khnn_triplet_features(triplets):
    """K-HNN / k-GWL 风格的手工 pair 统计（确定性，不查表）。

    对每个三元组 (a, e, b) 计算 Stat(a,b)：
      m           共享超边数
      size_mean   共享超边的平均元数
      cross       共同邻居顶点数（各自关联超边的成员并集之交，去掉 a/b 本身）
      deg(a), deg(b)  顶点度（关联超边数）
      arity(e)    当前超边的元数
      label0/1/2  k-GWL 的三类标签（不共享 / 共享一条 / 共享两条及以上）one-hot

    返回 {(h, r, t): np.array(9,)}。统计只用本次候选池，不依赖训练。
    """
    ent2edge = defaultdict(set)
    edge_members = defaultdict(set)
    for h, r, t in triplets:
        eid = int(r.split("<hyperedge>")[1])
        ent2edge[h].add(eid)
        ent2edge[t].add(eid)
        edge_members[eid].add(h)
        edge_members[eid].add(t)
    arity = {e: len(ms) for e, ms in edge_members.items()}
    nbr = {}
    for v, es in ent2edge.items():
        s = set()
        for e in es:
            s |= edge_members[e]
        s.discard(v)
        nbr[v] = s

    out = {}
    for h, r, t in triplets:
        eid = int(r.split("<hyperedge>")[1])
        shared = ent2edge[h] & ent2edge[t]
        m = len(shared)
        size_mean = (sum(arity[e] for e in shared) / m) if m else 0.0
        cross = len(nbr[h] & nbr[t])
        lab = 0 if m == 0 else (1 if m == 1 else 2)
        out[(h, r, t)] = np.array(
            [m, size_mean, cross, len(ent2edge[h]), len(ent2edge[t]), arity[eid],
             1.0 if lab == 0 else 0.0, 1.0 if lab == 1 else 0.0, 1.0 if lab == 2 else 0.0],
            dtype=np.float32)
    return out


def khnn_local_features(triplets, topics, cap_members=12, cap_ent_pairs=60):
    """K-HNN 风格的局部 2-set 超图：确定性两阶段传播 + readout。

    节点 = 共现实体对 (a,b)；初始特征 Stat(a,b) =
      [m, 共享超边平均元数, 共同邻居数, deg(a), deg(b), is_topic(a), is_topic(b)]
    阶段 1：在“共享实体”的 pair 图上做均值传播   h1 = [S, A@S]
    阶段 2：经原始超边聚合再回传到 pair          h2 = [h1, C@(B@h1)]
    readout：每条超边取成员 pair 的 mean/max → f_e (56 维)
    三元组特征 = [f_e, h2(pair(h,t))]（84 维）

    全部由统计/矩阵运算得到，确定性；MLP 由打分器承担。
    """
    import numpy as np
    from scipy import sparse

    ent2edge = defaultdict(set)
    edge_members = defaultdict(set)
    for h, r, t in triplets:
        eid = int(r.split("<hyperedge>")[1])
        ent2edge[h].add(eid)
        ent2edge[t].add(eid)
        edge_members[eid].add(h)
        edge_members[eid].add(t)
    edges = sorted(edge_members)
    eidx = {e: i for i, e in enumerate(edges)}
    arity = {e: len(ms) for e, ms in edge_members.items()}
    ents = sorted(ent2edge)
    nbr = {}
    for v in ents:
        s = set()
        for e in ent2edge[v]:
            s |= edge_members[e]
        s.discard(v)
        nbr[v] = s
    topic_set = set(topics or [])

    # ---- pair 节点 ----
    pair_id = {}
    pair_stat = []
    edge_pairs = [[] for _ in edges]
    for e in edges:
        ms = sorted(edge_members[e])[:cap_members]
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                key = (ms[i], ms[j])
                if key not in pair_id:
                    a, b = key
                    shared = ent2edge[a] & ent2edge[b]
                    m = len(shared)
                    size_mean = (sum(arity[x] for x in shared) / m) if m else 0.0
                    cross = len(nbr[a] & nbr[b])
                    pair_id[key] = len(pair_stat)
                    pair_stat.append([m, size_mean, cross, len(ent2edge[a]), len(ent2edge[b]),
                                      1.0 if a in topic_set else 0.0,
                                      1.0 if b in topic_set else 0.0])
                edge_pairs[eidx[e]].append(pair_id[key])
    P = len(pair_stat)
    S = np.asarray(pair_stat, dtype=np.float32) if P else np.zeros((0, 7), np.float32)

    # ---- A：共享实体的 pair 邻接（行归一化）----
    rows, cols = [], []
    for v in ents:
        ps = []
        for e in ent2edge[v]:
            for p in edge_pairs[eidx[e]]:
                ps.append(p)
        ps = sorted(set(ps))[:cap_ent_pairs]
        for i in ps:
            for j in ps:
                if i != j:
                    rows.append(i)
                    cols.append(j)
    A = sparse.coo_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(P, P)).tocsr()
    deg = np.asarray(A.sum(axis=1)).reshape(-1)
    A = sparse.diags(1.0 / np.clip(deg, 1, None)) @ A

    # ---- B：超边- pair 关联（行归一化）；C = B^T（行归一化）----
    er, ec = [], []
    for ei, ps in enumerate(edge_pairs):
        for p in ps:
            er.append(ei)
            ec.append(p)
    B = sparse.coo_matrix((np.ones(len(er), np.float32), (er, ec)), shape=(len(edges), P)).tocsr()
    bd = np.asarray(B.sum(axis=1)).reshape(-1)
    Bn = sparse.diags(1.0 / np.clip(bd, 1, None)) @ B
    C = B.T.tocsr()
    cd = np.asarray(C.sum(axis=1)).reshape(-1)
    Cn = sparse.diags(1.0 / np.clip(cd, 1, None)) @ C

    h0 = S
    h1 = np.concatenate([h0, A @ h0], axis=1) if P else np.zeros((0, 14), np.float32)
    g = Bn @ h1 if P else np.zeros((len(edges), 14), np.float32)
    h2 = np.concatenate([h1, Cn @ g], axis=1) if P else np.zeros((0, 28), np.float32)

    # ---- readout：每条超边的 mean / max ----
    e_mean = Bn @ h2 if P else np.zeros((len(edges), 28), np.float32)
    e_max = np.zeros_like(e_mean)
    for ei, ps in enumerate(edge_pairs):
        if ps:
            e_max[ei] = h2[ps].max(axis=0)
    e_feat = np.concatenate([e_mean, e_max], axis=1) if P else np.zeros((len(edges), 56), np.float32)

    out = {}
    zero = np.zeros(84, np.float32)
    for h, r, t in triplets:
        e = int(r.split("<hyperedge>")[1])
        p = pair_id.get((h, t))
        if p is None:
            p = pair_id.get((t, h))
        out[(h, r, t)] = (np.concatenate([e_feat[eidx[e]],
                                          h2[p] if p is not None else np.zeros(28, np.float32)])
                          if P else zero)
    return out


def make_features(triplets, topics, mode="dde"):
    if mode == "k2":
        return k2_features(triplets, topics)
    return dde_features(triplets, topics)
