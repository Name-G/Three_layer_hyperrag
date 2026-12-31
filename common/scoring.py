"""Shared path-enumeration, embedding-cache and scoring helpers."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from three_layer import budget as bmod
from three_layer import core as v2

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


def layer_of_layers(ls):
    return bmod.primary_layer(ls or [])


def primary_layer(e):
    return layer_of_layers(e.get("_layers") or [])


def edge_text(e):
    layer = primary_layer(e)
    ld = e.get("_layer_descriptions") or {}
    lk = e.get("_layer_keywords") or {}
    desc = str(ld.get(layer) or e.get("description") or "")
    kw = str(lk.get(layer) or e.get("keywords") or "")
    txt = (kw + ". " + desc).strip()
    if not txt:
        txt = " ".join(str(x) for x in (e.get("entity_set") or []))
    return txt


def edge_members(e, max_members=8):
    out = []
    for x in e.get("entity_set") or []:
        x = str(x)
        if x not in out:
            out.append(x)
    return out[:max_members]


def link_topics(names, text, qwords, keep_max=8):
    scored = []
    for n in names:
        ln = n.lower()
        if len(ln) >= 2 and re.search(r"(?<![a-z0-9])" + re.escape(ln) + r"(?![a-z0-9])", text):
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


def build_embedding_cache(raw, out_root: Path, modes):
    names_set, texts_set = set(), set()
    for qid, qd in raw.items():
        for mode in modes:
            s = qd[mode]["structured"]
            for e in s.get("hyperedges", []):
                for x in edge_members(e, 8):
                    names_set.add(x)
                texts_set.add(edge_text(e))
    names = sorted(names_set)
    edge_texts = sorted(texts_set)
    cache_path = Path(out_root) / "embeddings.npz"
    if cache_path.exists():
        try:
            z = np.load(cache_path, allow_pickle=True)
            if list(z["names"]) == names and list(z["edge_texts"]) == edge_texts:
                print(f"[emb] cache hit {len(names)} names / {len(edge_texts)} edge texts", flush=True)
                return ({n: z["name_vecs"][i] for i, n in enumerate(names)},
                        {t: z["edge_vecs"][i] for i, t in enumerate(edge_texts)})
        except Exception as exc:
            print(f"[emb] cache ignored: {exc}", flush=True)

    model = v2.get_model()
    import time
    t0 = time.time()
    print(f"[emb] encoding {len(names)} names ...", flush=True)
    name_vecs = model.encode(names, batch_size=64, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    print(f"[emb] encoding {len(edge_texts)} edge texts ...", flush=True)
    edge_vecs = model.encode(edge_texts, batch_size=32, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, names=np.array(names, dtype=object),
                        edge_texts=np.array(edge_texts, dtype=object),
                        name_vecs=name_vecs, edge_vecs=edge_vecs)
    print(f"[emb] saved {cache_path} in {time.time()-t0:.1f}s", flush=True)
    return ({n: name_vecs[i] for i, n in enumerate(names)},
            {t: edge_vecs[i] for i, t in enumerate(edge_texts)})


def mean_robust(per_question, mode, qids):
    ss = [per_question[q][mode] for q in qids]
    d = {}
    for k in ("patient", "guideline"):
        d[k] = round(sum(s["layer_coverage"][k]["coverage"] for s in ss) / len(ss), 3)
    uv = [s["layer_coverage"]["umls"]["coverage"] for s in ss
          if s["layer_coverage"]["umls"]["coverage"] is not None]
    d["umls"] = round(sum(uv) / len(uv), 3) if uv else None
    d["umls_n"] = len(uv)
    d["joint_mean"] = round(sum(s["layer_coverage"]["joint_mean"] for s in ss) / len(ss), 3)
    d["joint_full"] = sum(1 for s in ss if s["layer_coverage"]["joint_full"])
    d["context_chars"] = round(sum(s["context_chars"] for s in ss) / len(ss), 0)
    d["high_order_edges"] = round(sum(s["high_order_edges"] for s in ss) / len(ss), 1)
    return d
