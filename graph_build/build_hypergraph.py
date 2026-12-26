"""在 GraphRAG-Bench 语料上建超图，**完整照搬 Hyper-RAG 的建图链路**。

与 `hyperrag/operate.py` 对齐的环节：
  1. 分块：tiktoken cl100k，1200 token / 100 overlap，chunk_id = md5(content)；
  2. 抽取：`PROMPTS["entity_extraction"]`（直接读原文件，示例取 examples[3]）；
  3. **gleaning**：`entity_extract_max_gleaning = 1` —— 首次抽完后追加一次
     `entity_continue_extraction`（带对话历史），结果拼到第一次的输出后面；
  4. 合并：实体按大写名、超边按成员集合（sorted tuple）去重，
     description / keywords / source_id 用 `<SEP>` 拼接，weight 相加；
  5. **合并后摘要**：实体描述 ≥500 token、关系描述 ≥750、关系关键词 ≥100 时，
     各调一次 `summarize_*` 把多条拼在一起的文本压成一条（阈值同 Hyper-RAG）；
  6. 补闭包：超边成员若不在顶点表，插 UNKNOWN 占位顶点。

尚未对齐（会影响可比性，已记录）：
  · 官方是"每次 upsert 增量摘要"，这里是"全部合并完后统一摘要"——
    触发条件和 prompt 相同，但调用次数更少、顺序不同；
  · 官方写 hyperdb 并同时建实体/超边向量库；这里只落 JSON，向量在检索阶段再算；
  · 官方 `additional_properties` 也做摘要，这里不存这个字段。

断点续跑：每完成一块就往 `raw.jsonl` 追加一行，重跑自动跳过已完成的。

用法：
    python scripts/bench_build_graph.py --subset medical --workers 2 \
        --out-dir caches/bench_medical
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from config import GRAPHRAG_BENCH_ROOT, CACHE_ROOT, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY  # noqa: E402
from graph_build.hyperrag_io import (  # noqa: E402
    DONE, LLM, REC, SEP, load_hyperrag_prompt, parse_records,
)
GRAPH_SEP = "<SEP>"

# 阈值，照抄 hyperrag/hyperrag.py
ENTITY_SUMMARY_TOKENS = 500
RELATION_SUMMARY_TOKENS = 750
RELATION_KEYWORDS_TOKENS = 100
MAX_GLEANING = 1


def md5(s: str) -> str:
    return hashlib.md5(s.encode()).hexdigest()


def clean_name(s: str) -> str:
    """等价于 hyperrag.utils.clean_str(name).upper()。"""
    s = html.unescape(str(s).strip())
    s = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.upper()


def chunk_by_tokens(text: str, enc, size: int, overlap: int) -> list[tuple[str, str]]:
    ids = enc.encode(text)
    out = []
    for start in range(0, len(ids), size - overlap):
        piece = enc.decode(ids[start:start + size]).strip()
        if piece:
            out.append(("chunk-" + md5(piece), piece))
        if start + size >= len(ids):
            break
    return out


def uniq(seq: list[str]) -> list[str]:
    return list(dict.fromkeys(x for x in seq if x and x.strip()))


def build_graph(rows: list[dict], summarize=None, enc=None, log=print,
                sum_workers: int = 4) -> dict:
    """合并逐块抽取结果；summarize(kind, fields, fallback) 为 None 时只拼接不摘要。"""
    vertices: dict[str, dict] = {}
    edges: dict[frozenset, dict] = {}

    def touch_vertex(name: str, cid: str, desc: str = "", typ: str = "UNKNOWN"):
        v = vertices.get(name)
        if v is None:
            vertices[name] = dict(name=name, type=typ, descriptions=[desc] if desc else [],
                                  source_id=cid, degree=0)
        else:
            if desc:
                v["descriptions"].append(desc)
            if cid not in v["source_id"].split(GRAPH_SEP):
                v["source_id"] += GRAPH_SEP + cid

    for r in rows:
        cid = r["chunk_id"]
        for e in r["parsed"]["entities"]:
            name = clean_name(e["name"])
            if name:
                touch_vertex(name, cid, e["desc"], e["type"].strip('"'))
        for key in ("low", "high"):
            for e in r["parsed"][key]:
                members = [clean_name(m) for m in e["members"]]
                members = list(dict.fromkeys(m for m in members if m))
                if len(members) < 2:
                    continue
                k = frozenset(members)
                try:
                    w = float(str(e.get("weight", "")).strip('"'))
                except ValueError:
                    w = 0.75
                if k in edges:
                    edges[k]["weight"] += w
                    if e.get("desc"):
                        edges[k]["descriptions"].append(e["desc"].strip())
                    if e.get("keywords"):
                        edges[k]["keywords"].append(e["keywords"].strip())
                    if cid not in edges[k]["source_id"].split(GRAPH_SEP):
                        edges[k]["source_id"] += GRAPH_SEP + cid
                else:
                    edges[k] = dict(members=sorted(members), arity=len(members),
                                    descriptions=[e.get("desc", "").strip()],
                                    keywords=[e.get("keywords", "").strip()],
                                    weight=w, source_id=cid)

    # ---- 合并后的摘要（阈值同官方）；多个实体/超边并发摘要
    n_sum_e = n_sum_r = n_sum_k = 0
    if summarize is not None and enc is not None:
        jobs = []                                  # (kind, fields, fallback, setter)
        for name, v in vertices.items():
            ds = uniq(v["descriptions"])
            joined = GRAPH_SEP.join(ds)
            if len(enc.encode(joined)) >= ENTITY_SUMMARY_TOKENS:
                jobs.append(("entity", dict(entity_name=name, description_list=ds), joined,
                             lambda v=v, x=None: v.__setitem__("summary", x)))
            else:
                v["summary"] = joined
        for e in edges.values():
            ds = uniq(e["descriptions"])
            joined = GRAPH_SEP.join(ds)
            if len(enc.encode(joined)) >= RELATION_SUMMARY_TOKENS:
                jobs.append(("relation", dict(relation_name=str(tuple(e["members"])),
                                              relation_description_list=ds), joined,
                             lambda e=e, x=None: e.__setitem__("summary", x)))
            else:
                e["summary"] = joined
            ks = uniq(e["keywords"])
            kj = GRAPH_SEP.join(ks)
            if len(enc.encode(kj)) >= RELATION_KEYWORDS_TOKENS:
                jobs.append(("keywords", dict(relation_name=str(tuple(e["members"])),
                                              keywords_list=ks), kj,
                             lambda e=e, x=None: e.__setitem__("summary_keywords", x)))
            else:
                e["summary_keywords"] = kj

        with ThreadPoolExecutor(max_workers=sum_workers) as ex:
            futs = {ex.submit(summarize, k, f, fb): (k, setter, fb)
                    for k, f, fb, setter in jobs}
            for fu in as_completed(futs):
                kind, setter, fb = futs[fu]
                try:
                    setter(x=fu.result())
                except Exception as exc:
                    log(f"  摘要失败 {kind}: {type(exc).__name__}")
                    setter(x=fb)
                if kind == "entity":
                    n_sum_e += 1
                elif kind == "relation":
                    n_sum_r += 1
                else:
                    n_sum_k += 1
        log(f"  摘要调用：实体 {n_sum_e} / 关系描述 {n_sum_r} / 关系关键词 {n_sum_k}")
    else:
        for v in vertices.values():
            v["summary"] = GRAPH_SEP.join(uniq(v["descriptions"]))
        for e in edges.values():
            e["summary"] = GRAPH_SEP.join(uniq(e["descriptions"]))
            e["summary_keywords"] = GRAPH_SEP.join(uniq(e["keywords"]))

    # ---- 输出（字段与 Hyper-RAG 的 graph.json 同构）
    out_v = {}
    for name, v in vertices.items():
        out_v[name] = dict(name=name, type=v["type"], description=v["summary"],
                           props="", source_id=v["source_id"], degree=0)
    out_e = []
    for e in edges.values():
        for m in e["members"]:
            if m not in out_v:
                out_v[m] = dict(name=m, type="UNKNOWN", description="UNKNOWN", props="",
                                source_id=e["source_id"], degree=0)
            out_v[m]["degree"] += 1
        out_e.append(dict(members=e["members"], arity=e["arity"],
                          description=e["summary"], keywords=e["summary_keywords"],
                          weight=e["weight"], source_id=e["source_id"]))
    out_e.sort(key=lambda x: -x["weight"])
    return dict(vertices=out_v, hyperedges=out_e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="medical", choices=["medical", "novel"])
    ap.add_argument("--chunk-size", type=int, default=1200)
    ap.add_argument("--overlap", type=int, default=100)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-gleaning", action="store_true", help="关掉第二次补抽（不推荐）")
    ap.add_argument("--no-summary", action="store_true", help="关掉合并后摘要（不推荐）")
    ap.add_argument("--no-think", action="store_true", default=True)
    ap.add_argument("--think", dest="no_think", action="store_false")
    ap.add_argument("--repeat-penalty", type=float, default=1.1)
    ap.add_argument("--max-tokens", type=int, default=32768)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--lang", default="English")
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--api-key", default=LLM_API_KEY)
    ap.add_argument("--bench-root", default=str(GRAPHRAG_BENCH_ROOT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    out_dir = Path(args.out_dir or str(CACHE_ROOT / f"bench_{args.subset}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"

    bench = Path(args.bench_root)
    corpus = json.loads((bench / "Datasets" / "Corpus" / f"{args.subset}.json")
                        .read_text(encoding="utf-8"))
    texts = [corpus["context"]] if args.subset == "medical" else [x["context"] for x in corpus]
    chunks: list[tuple[str, str]] = []
    for t in texts:
        chunks += chunk_by_tokens(t, enc, args.chunk_size, args.overlap)
    if args.limit:
        chunks = chunks[:args.limit]
    (out_dir / "chunks.json").write_text(
        json.dumps({cid: txt for cid, txt in chunks}, ensure_ascii=False), encoding="utf-8")
    print(f"{args.subset}: {len(chunks)} 块 → {out_dir}", flush=True)

    done = set()
    if raw_path.exists():
        for line in raw_path.read_text(encoding="utf-8").splitlines():
            try:
                done.add(json.loads(line)["chunk_id"])
            except Exception:
                pass
        print(f"已完成 {len(done)} 块，续跑剩余 {len(chunks)-len(done)} 块", flush=True)

    PROMPTS = load_hyperrag_prompt()
    example_str = PROMPTS["entity_extraction_examples"][3].format(
        tuple_delimiter=SEP, record_delimiter=REC, completion_delimiter=DONE)
    ctx = dict(language=args.lang,
               entity_types="disease,drug,chemical,gene/protein,anatomy,organism,"
                            "procedure,symptom,biomarker,geo,organization",
               tuple_delimiter=SEP, record_delimiter=REC, completion_delimiter=DONE,
               examples=example_str)
    base = PROMPTS["entity_extraction"]
    continue_prompt = PROMPTS["entity_continue_extraction"]

    llm = LLM(args.base_url, args.model, args.api_key, args.no_think, args.timeout,
              max_tokens=args.max_tokens, repeat_penalty=args.repeat_penalty)

    write_lock = threading.Lock()
    t0 = time.time()

    def work(item):
        cid, text = item
        prompt = base.format(**ctx, input_text=text)
        out, dt, usage = llm(prompt)
        sec = dt
        if not args.no_gleaning:                       # 与 operate.py 的 gleaning 循环等价
            for _ in range(MAX_GLEANING):
                msgs = [{"role": "user", "content": prompt},
                        {"role": "assistant", "content": out},
                        {"role": "user", "content": continue_prompt}]
                extra, dt2, u2 = llm.chat(msgs)
                sec += dt2
                usage = {k: usage.get(k, 0) + u2.get(k, 0) for k in set(usage) | set(u2)}
                out += extra
        return dict(chunk_id=cid, out=out, parsed=parse_records(out),
                    sec=round(sec, 1), usage=usage)

    todo = [c for c in chunks if c[0] not in done]
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, c): c for c in todo}
        for i, f in enumerate(as_completed(futs), 1):
            cid, _ = futs[f]
            try:
                rec = f.result()
            except Exception as e:
                print(f"  ✗ {cid} {type(e).__name__}: {e}", flush=True)
                continue
            with write_lock:
                with raw_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            el = time.time() - t0
            print(f"  [{i}/{len(todo)}] {cid} 实体 {len(rec['parsed']['entities'])} "
                  f"低 {len(rec['parsed']['low'])} 高 {len(rec['parsed']['high'])} "
                  f"{rec['sec']:.0f}s  ETA {el/i*(len(todo)-i)/60:.0f}min", flush=True)

    rows = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def summarize(kind: str, fields: dict, fallback: str) -> str:
        key = {"entity": "summarize_entity_descriptions",
               "relation": "summarize_relation_descriptions",
               "keywords": "summarize_relation_keywords"}[kind]
        try:
            text = PROMPTS[key].format(**fields)
        except KeyError:
            return fallback
        out, _, _ = llm(text)
        return out.strip() or fallback

    g = build_graph(rows, summarize=None if args.no_summary else summarize, enc=enc)
    (out_dir / "graph.json").write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
    print(f"\n顶点 {len(g['vertices'])}  超边 {len(g['hyperedges'])}  → {out_dir/'graph.json'}",
          flush=True)


if __name__ == "__main__":
    main()
