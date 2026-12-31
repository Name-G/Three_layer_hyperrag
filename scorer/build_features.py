"""Build path-scorer feature datasets from a graph, questions and keywords.

This script turns a user-provided split (a list of question IDs) into an NPZ
feature file with:

    X : float32 feature matrix, shape [N, D]
    y : float32 labels, shape [N]
    ids : question IDs handled by this build

The resulting file can be passed directly to ``scorer/train.py``.

Example:
    python scorer/build_features.py --dataset-name "$DATASET_NAME" \
        --dataset-size "$DATASET_SIZE" --split-file split.json --split train \
        --graph graph.json --questions questions.json \
        --keywords keywords.json --out features_train.npz
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict, deque
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config import BENCH_CACHE, GRAPHRAG_BENCH_ROOT, OUTPUT_ROOT, resolve  # noqa: E402
from common.run_spec import add_dataset_args, output_file  # noqa: E402
from common.struct_features import make_features  # noqa: E402

HID = 3
STOPW = {
    "the", "and", "for", "with", "from", "that", "this", "were", "was", "are",
    "his", "her", "its", "their", "what", "which", "who", "whom", "when",
    "where", "how", "did", "does", "has", "have", "had", "one", "two", "also",
    "into", "over", "can", "may", "should", "would", "why", "not",
}


def load_question_records(path: Path) -> list[dict]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, list):
        return [dict(x) for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        out = []
        for key, val in obj.items():
            if isinstance(val, list):
                for x in val:
                    if isinstance(x, dict):
                        rec = dict(x)
                        rec.setdefault("id", key)
                        out.append(rec)
            elif isinstance(val, dict):
                rec = dict(val)
                rec.setdefault("id", key)
                out.append(rec)
        return out
    raise SystemExit(f"unsupported question file format: {path}")


def load_ids(path: Path, split: str) -> list[str]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(obj, dict):
        if split and split in obj:
            vals = obj[split]
        else:
            vals = obj.get("ids", [])
    elif isinstance(obj, list):
        vals = obj
    else:
        raise SystemExit("ids file must be a list or an object with split lists")
    out = []
    for x in vals:
        if isinstance(x, dict):
            x = x.get("id")
        if x is not None:
            out.append(str(x))
    return out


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--graph", default=str(BENCH_CACHE / "graph.json"))
    ap.add_argument("--questions",
                    default=str(GRAPHRAG_BENCH_ROOT / "Datasets" / "Questions" / "medical_questions.json"))
    ap.add_argument("--keywords", default=str(OUTPUT_ROOT / "ll_hl_keywords.json"))
    ap.add_argument("--split-file", required=True, help="Split JSON or ID-list JSON")
    ap.add_argument("--split", default="train", help="Key inside a split JSON (train/val/test)")
    add_dataset_args(ap)
    ap.add_argument("--emb-cache", default="", help="Default: <graph_dir>/emb15_<graph_stem>.npz")
    ap.add_argument("--out", default="", help="Output NPZ path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hops", type=int, default=3)
    ap.add_argument("--max-edges", type=int, default=400)
    ap.add_argument("--all-targets", action="store_true", default=True,
                    help="Use paths to all non-topic gold entities")
    ap.add_argument("--no-all-targets", dest="all_targets", action="store_false")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--struct", choices=["dde"], default="dde")
    ap.add_argument("--chain-pairs", default="",
                    help="Optional entity-pair JSON used as positive paths")
    ap.add_argument("--pos-mode", choices=["shortest", "chain_strict", "chain_inpool"],
                    default="shortest")
    ap.add_argument("--cross-neg", type=int, default=0,
                    help="Cross-question negatives per question")
    ap.add_argument("--cross-same-hop", action="store_true",
                    help="Restrict cross-question negatives to the positive hop count")
    args = ap.parse_args()

    from common.embedder import Embedder

    G = json.loads(resolve(args.graph).read_text(encoding="utf-8"))
    V, E = G["vertices"], G["hyperedges"]
    names = list(V)
    chain_map = {}
    if args.chain_pairs:
        for row in json.loads(resolve(args.chain_pairs).read_text(encoding="utf-8")):
            chain_map[row["id"]] = row.get("pairs") or []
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

    question_records = load_question_records(resolve(args.questions))
    if len(question_records) != args.dataset_size:
        raise SystemExit(
            f"dataset size mismatch: --dataset-size={args.dataset_size}, "
            f"but question file contains {len(question_records)} questions"
        )
    qs = {str(q["id"]): q for q in question_records}
    ids = load_ids(resolve(args.split_file), args.split)
    missing = [qid for qid in ids if qid not in qs]
    if missing:
        raise SystemExit(f"{len(missing)} IDs are missing from the question file, e.g. {missing[:5]}")
    kws = json.loads(resolve(args.keywords).read_text(encoding="utf-8"))

    rng = random.Random(args.seed)
    emb = Embedder(device=args.device, batch_size=64)
    gpath = resolve(args.graph)
    emb_cache = resolve(args.emb_cache) if args.emb_cache else (gpath.parent / f"emb15_{gpath.stem}.npz")
    z = np.load(emb_cache, allow_pickle=True)
    if str(z["key"]) != f"{gpath.stat().st_mtime_ns}:{gpath.stat().st_size}":
        raise SystemExit("graph embedding cache does not match the current graph")
    nm, rm = z["nm"], z["rm"]
    nm = nm / np.clip(np.linalg.norm(nm, axis=1, keepdims=True), 1e-9, None)
    rm = rm / np.clip(np.linalg.norm(rm, axis=1, keepdims=True), 1e-9, None)

    toks = {n: [w for w in re.findall(r"[a-z]+", low[n]) if len(w) >= 3 and w not in STOPW]
            for n in names}

    def shortest_path(triplets, topics, targets, first_only=True):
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
        for qid in ids:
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
        print(f"cross-question negatives: pools={len(cross_cache)} positive-edge index={len(pos_index)}",
              flush=True)

    X, y, used_q = [], [], 0
    n_target_empty = n_no_path = 0
    for n, qid in enumerate(ids, 1):
        if n % 50 == 0:
            print(f"  [{n}/{len(ids)}] used questions={used_q} rows={len(X)}", flush=True)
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
        dde = make_features(triplets, topics, args.struct)
        for lab, lst in ((1, path), (0, neg)):
            for h, r, t in lst:
                if h not in dde or t not in dde:
                    continue
                X.append(np.concatenate([qv, nm[n2i[h]], rm[int(r.split("<hyperedge>")[1])],
                                         nm[n2i[t]], dde[h], dde[t]]))
                y.append(lab)
        if n % 50 == 0:
            print(f"  [{n}/{len(ids)}] used questions={used_q} rows={len(X)}", flush=True)

    if not X:
        raise SystemExit("no feature rows were generated from the supplied split")
    X = np.stack(X).astype(np.float32)
    y = np.array(y, np.float32)
    out_path = resolve(args.out) if args.out else output_file(
        OUTPUT_ROOT, args, "features", args.split, ext=".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, X=X, y=y, ids=np.array(ids, dtype=object))
    print(
        f"rows={len(X)} positives={int(y.sum())} used_questions={used_q} "
        f"empty_targets={n_target_empty} unreachable={n_no_path} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
