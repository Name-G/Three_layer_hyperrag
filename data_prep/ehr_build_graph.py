"""Extract and merge a hypergraph from EHR discharge-summary chunks.

The script runs structured entity/hyperedge extraction on each chunk, merges
the records and writes raw extraction logs, chunks, the selected subset and
graph.json into the chosen cache directory.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import EHR_CACHE, LLM_BASE_URL, LLM_MODEL, LLM_API_KEY, resolve  # noqa: E402
from graph_build.build_hypergraph import build_graph  # noqa: E402
from graph_build.hyperrag_io import (  # noqa: E402
    DONE, LLM, REC, SEP, load_hyperrag_prompt, parse_records,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(EHR_CACHE / "sections.json"))
    ap.add_argument("--num-notes", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="0 = all matching questions")
    ap.add_argument("--chunk-limit", type=int, default=0, help="调试用：只跑前 N 个块")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-gleaning", action="store_true")
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--repeat-penalty", type=float, default=1.1)
    ap.add_argument("--lang", default="English")
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--api-key", default=LLM_API_KEY)
    ap.add_argument("--out-dir", default=str(EHR_CACHE))
    args = ap.parse_args()

    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "raw.jsonl"

    data = json.loads(resolve(args.data).read_text(encoding="utf-8"))
    picked = [q for q in data if q["num_notes"] == args.num_notes]
    if args.limit:
        picked = picked[: args.limit]
    chunks: dict[str, str] = {}
    for q in picked:
        for cid, c in q["chunks"].items():
            chunks[cid] = c["text"]
    if args.chunk_limit:
        chunks = dict(list(chunks.items())[: args.chunk_limit])
    (out_dir / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False), encoding="utf-8")
    (out_dir / "subset.json").write_text(json.dumps(picked, ensure_ascii=False), encoding="utf-8")
    print(f"{len(picked)} 题 → {len(chunks)} 块", flush=True)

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

    llm = LLM(args.base_url, args.model, args.api_key, True, args.timeout,
              max_tokens=args.max_tokens, repeat_penalty=args.repeat_penalty)

    write_lock = threading.Lock()
    t0 = time.time()

    def work(item):
        cid, text = item
        prompt = base.format(**ctx, input_text=text)
        out, dt, usage = llm(prompt)
        sec = dt
        if not args.no_gleaning:
            msgs = [{"role": "user", "content": prompt},
                    {"role": "assistant", "content": out},
                    {"role": "user", "content": continue_prompt}]
            extra, dt2, u2 = llm.chat(msgs)
            sec += dt2
            out += extra
        return dict(chunk_id=cid, out=out, parsed=parse_records(out), sec=round(sec, 1))

    todo = [(cid, t) for cid, t in chunks.items() if cid not in done]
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
                  f"{rec['sec']:.0f}s ETA {el/i*(len(todo)-i)/60:.0f}min", flush=True)

    rows = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    g = build_graph(rows, summarize=None, enc=None)
    (out_dir / "graph.json").write_text(json.dumps(g, ensure_ascii=False), encoding="utf-8")
    print(f"顶点 {len(g['vertices'])}  超边 {len(g['hyperedges'])} → {out_dir/'graph.json'}",
          flush=True)


if __name__ == "__main__":
    main()
