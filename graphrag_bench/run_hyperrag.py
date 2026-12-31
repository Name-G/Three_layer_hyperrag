"""Run the baseline hypergraph query pipeline and write delivered contexts.

The existing graph and chunks are loaded into the hypergraph query storage and
queried with the configured query mode.  Dataset identity and query parameters
are user-supplied command-line arguments.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import (  # noqa: E402
    BENCH_CACHE, CACHE_ROOT, OUTPUT_ROOT, GRAPHRAG_BENCH_ROOT,
    LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, EMB_MODEL_PATH, resolve,
)
from common.run_spec import add_dataset_args, output_file, validate_dataset_size  # noqa: E402


async def main_async(args) -> None:
    from openai import AsyncOpenAI
    from hyperrag import HyperRAG, QueryParam
    from hyperrag.utils import EmbeddingFunc, compute_mdhash_id
    from common.embedder import Embedder

    emb_model = Embedder(model_path=EMB_MODEL_PATH, device=args.device, batch_size=args.emb_batch)

    async def embed_func(texts):
        return emb_model.encode(list(texts))

    work = resolve(args.workdir)
    if args.fresh and work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)

    async with __import__("contextlib").AsyncExitStack():
        llm_cli = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)

        async def llm_func(prompt, system_prompt=None, history_messages=None, **kwargs):
            msgs = []
            if system_prompt:
                msgs.append({"role": "system", "content": system_prompt})
            msgs.extend(history_messages or [])
            msgs.append({"role": "user", "content": prompt})
            r = await llm_cli.chat.completions.create(
                model=args.model, messages=msgs, temperature=0, max_tokens=args.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": False},
                            "repeat_penalty": 1.1})
            return (r.choices[0].message.content or "").strip()

        rag = HyperRAG(
            working_dir=str(work),
            embedding_func=EmbeddingFunc(embedding_dim=1024, max_token_size=8192,
                                         func=embed_func),
            embedding_batch_num=16,
            embedding_func_max_async=4,
            llm_model_func=llm_func,
            llm_model_name=args.model,
            llm_model_max_async=2,
            enable_llm_cache=True,
        )

        marker = work / ".hydrated"
        if marker.exists() and not args.fresh:
            print("图已灌入，跳过", flush=True)
        else:
            G = json.loads(resolve(args.graph).read_text(encoding="utf-8"))
            chunks = json.loads(resolve(args.chunks).read_text(encoding="utf-8"))
            verts = G["vertices"]
            edges = G["hyperedges"]
            print(f"灌入：顶点 {len(verts)} 超边 {len(edges)} 块 {len(chunks)}", flush=True)

            await rag.text_chunks.upsert(
                {cid: {"content": t} for cid, t in chunks.items()})
            print("  文本块 ok", flush=True)

            await rag.entities_vdb.upsert({
                name: {"entity_name": name,
                       "content": name + " " + (v.get("description") or "")[:300]}
                for name, v in verts.items()})
            print("  实体向量 ok", flush=True)

            rels = {}
            for e in edges:
                key = compute_mdhash_id(str(sorted(e["members"])), prefix="rel-")
                rels[key] = {"id_set": list(e["members"]),
                             "content": (e.get("keywords") or "") + " " +
                                        (e.get("description") or "")[:300]}
            await rag.relationships_vdb.upsert(rels)
            print("  关系向量 ok", flush=True)

            hg = rag.chunk_entity_relation_hypergraph
            for name, v in verts.items():
                await hg.upsert_vertex(name, {
                    "entity_type": v.get("type") or "UNKNOWN",
                    "description": v.get("description") or "",
                    "additional_properties": v.get("props") or "",
                    "source_id": v.get("source_id") or "",
                })
            for e in edges:
                await hg.upsert_hyperedge(e["members"], {
                    "description": e.get("description") or "",
                    "keywords": e.get("keywords") or "",
                    "weight": e.get("weight") or 1.0,
                    "source_id": e.get("source_id") or "",
                })
            await rag._insert_done()
            marker.write_text("ok", encoding="utf-8")
            print("灌入完成", flush=True)

        bench_root = Path(args.bench_root)
        qs_all = json.loads((bench_root / "Datasets" / "Questions" / "medical_questions.json")
                            .read_text(encoding="utf-8"))
        if args.ids_file:
            want = [x["id"] for x in json.loads(resolve(args.ids_file).read_text(encoding="utf-8"))]
            validate_dataset_size(args, len(want), "IDs in ids file")
            order = {qid: i for i, qid in enumerate(want)}
            qs = sorted((q for q in qs_all if q["id"] in order), key=lambda q: order[q["id"]])
        else:
            want_types = None if args.qtypes == "all" else {
                s.strip() for s in args.qtypes.split(",") if s.strip()}
            qs = [q for q in qs_all if want_types is None or q["question_type"] in want_types]
        if args.limit:
            qs = qs[:args.limit]
        print(f"题：{len(qs)}", flush=True)

        out_path = resolve(args.out) if args.out else output_file(OUTPUT_ROOT / "graphrag_bench", args, "baseline_hyperrag")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        part = out_path.with_suffix(".partial.jsonl")
        done = {}
        if part.exists():
            for line in part.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                    done[r["id"]] = r
                except Exception:
                    pass
            print(f"已有逐题结果 {len(done)} 条，跳过", flush=True)

        results = []
        for i, q in enumerate(qs, 1):
            if q["id"] in done:
                results.append(done[q["id"]])
                continue
            ctx = await rag.aquery(
                q["question"],
                param=QueryParam(mode=args.mode, only_need_context=True, top_k=args.top_k))
            ctx = "" if ctx is None else str(ctx)
            rec = dict(id=q["id"], question=q["question"], source=q.get("source"),
                       context=ctx, evidence=q.get("evidence", ""),
                       question_type=q.get("question_type"),
                       generated_answer="", ground_truth=q.get("answer"))
            results.append(rec)
            with part.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"  [{i}/{len(qs)}] {q['id']} context {len(ctx)} 字符", flush=True)

        out = out_path
        out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"已写 {out}（{len(results)} 题）")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qtypes", default="Complex Reasoning",
                    help='题型，逗号分隔；"all"=全部')
    ap.add_argument("--workdir", default=str(CACHE_ROOT / "hyperrag_medical"))
    ap.add_argument("--graph", default=str(BENCH_CACHE / "graph.json"))
    ap.add_argument("--chunks", default=str(BENCH_CACHE / "chunks.json"))
    ap.add_argument("--bench-root", default=str(GRAPHRAG_BENCH_ROOT))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--emb-batch", type=int, default=32)
    ap.add_argument("--mode", default="hyper")
    ap.add_argument("--top-k", type=int, default=60)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--api-key", default=LLM_API_KEY)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--out", default="", help="Output JSON path (default includes dataset identity)")
    add_dataset_args(ap)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
