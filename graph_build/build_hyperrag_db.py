"""把 CKM_Book_GuideLines/files/guidelines 下每个文档用 Hyper-RAG 建图方法写入
独立子数据库（CKM_database/<文档名>/，标准 HyperRAG working_dir 产物）。

- 每个文档一个 HyperRAG 实例、一个 working_dir；支持断点续跑：
  * 文档完成会写 _DONE.json，重跑跳过；
  * LLM 调用额外落盘到 working_dir/llm_disk_cache.jsonl（按 prompt hash），
    中途中断后重跑同一文档可直接复用已完成的抽取结果。
- 文本提取：txt 直接读；pdf 用 PyPDF2；docx 用 docx2txt（与 FileManager 一致）。
- 同名不同后缀（房颤.pdf / 房颤.txt）的数据库名加后缀区分。

用法（用 HyperRAG 环境，在 Hyper-RAG 目录下）：
    ~/anaconda3/envs/HyperRAG/bin/python reproduce/build_ckm_databases.py
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    THREE_LAYER_ROOT, EMB_MODEL_PATH, EMB_DIM,
    LLM_API_KEY, LLM_BASE_URL, LLM_MODEL,
)
from hyperrag import HyperRAG  # noqa: E402
from hyperrag.utils import EmbeddingFunc  # noqa: E402
from hyperrag.llm import openai_complete_if_cache  # noqa: E402

DEFAULT_SRC = THREE_LAYER_ROOT / "files" / "guidelines"
DEFAULT_DB = THREE_LAYER_ROOT / "CKM_database"

_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer(
            EMB_MODEL_PATH,
            device="cpu",
            prompts={
                "query": "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
                "document": "",
            },
        )
    return _model


async def embedding_func(texts: list[str], prompt_name: str = "document") -> np.ndarray:
    model = get_model()
    return model.encode(texts, convert_to_numpy=True, prompt_name=prompt_name)


def read_doc(path: Path) -> str:
    suf = path.suffix.lower()
    if suf in (".txt", ".md"):
        return path.read_text(encoding="utf-8")
    if suf == ".pdf":
        import PyPDF2
        reader = PyPDF2.PdfReader(str(path))
        return "".join((pg.extract_text() or "") + "\n" for pg in reader.pages)
    if suf == ".docx":
        import docx2txt
        return docx2txt.process(str(path))
    raise ValueError(f"unsupported: {path}")


def make_llm_func(cache_path: Path, max_tokens: int,
                  base_url: str = LLM_BASE_URL, model: str = LLM_MODEL,
                  api_key: str = LLM_API_KEY):
    lock = threading.Lock()
    cache: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                cache[r["k"]] = r["v"]
            except Exception:
                pass

    def key_of(prompt, system_prompt, history_messages):
        h = hashlib.md5()
        h.update((system_prompt or "").encode())
        h.update(b"\0" + prompt.encode())
        for m in history_messages or []:
            h.update(b"\0" + str(m.get("role", "")).encode() + b":" +
                     str(m.get("content", "")).encode())
        return h.hexdigest()

    async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
        k = key_of(prompt, system_prompt, history_messages)
        v = cache.get(k)
        if v is not None:
            return v
        out = await openai_complete_if_cache(
            model,
            prompt,
            system_prompt=system_prompt,
            history_messages=history_messages,
            api_key=api_key,
            base_url=base_url,
            **kwargs,
        )
        cache[k] = out
        with lock:
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": k, "v": out}, ensure_ascii=False) + "\n")
        return out

    return llm_model_func


def db_name_for(p: Path, stem_counts: Counter) -> str:
    stem = p.stem
    if stem_counts[stem] > 1:
        stem = f"{stem}_{p.suffix.lstrip('.').lower()}"
    stem = re.sub(r"[^\w一-鿿.\-]+", "_", stem)
    return stem or "default"


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(DEFAULT_SRC))
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--only", default="", help="只跑指定文件名，逗号分隔")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-async", type=int, default=2)
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    ap.add_argument("--api-key", default=LLM_API_KEY)
    args = ap.parse_args()

    src = Path(args.src)
    dbroot = Path(args.db)
    dbroot.mkdir(parents=True, exist_ok=True)
    files = sorted([p for p in src.iterdir()
                    if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf", ".docx")])
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        files = [p for p in files if p.name in want]
    stems = Counter(p.stem for p in files)

    # 小文档先跑，早出结果
    sized = []
    for p in files:
        try:
            txt = read_doc(p)
        except Exception as e:
            print(f"!! 读取失败 {p.name}: {e}", flush=True)
            continue
        sized.append((len(txt), p, txt))
    sized.sort(key=lambda x: x[0])

    manifest_path = dbroot / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"documents": {}}

    for chars, p, text in sized:
        dbname = db_name_for(p, stems)
        wd = dbroot / dbname
        done_path = wd / "_DONE.json"
        if done_path.exists():
            print(f"[skip] {p.name} -> {dbname} (done)", flush=True)
            manifest["documents"].setdefault(p.name, {})
            manifest["documents"][p.name].update(
                db=dbname, status="done", chars=chars,
                done=json.loads(done_path.read_text(encoding="utf-8")))
            manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            continue
        wd.mkdir(parents=True, exist_ok=True)
        print(f"\n=== [{p.name}] -> {dbname}  chars={chars}  {time.strftime('%H:%M:%S')}", flush=True)
        t0 = time.time()
        llm_func = make_llm_func(wd / "llm_disk_cache.jsonl", args.max_tokens,
                                 base_url=args.base_url, model=args.model, api_key=args.api_key)
        rag = HyperRAG(
            working_dir=str(wd),
            llm_model_func=llm_func,
            llm_model_max_async=args.max_async,
            llm_model_kwargs={
                "max_tokens": args.max_tokens,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            },
            embedding_func=EmbeddingFunc(
                embedding_dim=EMB_DIM, max_token_size=8192, func=embedding_func
            ),
        )
        ok = False
        err = None
        for attempt in range(1, 3):
            try:
                await rag.ainsert(text)
                ok = True
                break
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                print(f"  !! {p.name} 第 {attempt} 次失败: {err}", flush=True)
                await asyncio.sleep(10)
        dt = time.time() - t0
        info = dict(
            source_file=p.name, db=dbname, chars=chars,
            status="done" if ok else "failed", error=err,
            elapsed_sec=round(dt, 1), time=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        if ok:
            try:
                from hyperdb import HypergraphDB
                hg = HypergraphDB()
                hg.load(str(wd / "hypergraph_chunk_entity_relation.hgdb"))
                info["vertices"] = len(list(hg.all_v))
                info["hyperedges"] = len(list(hg.all_e))
            except Exception as e:
                info["hg_error"] = str(e)
            try:
                info["chunks"] = len(json.loads((wd / "kv_store_text_chunks.json").read_text(encoding="utf-8")))
            except Exception:
                pass
            done_path.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        manifest["documents"][p.name] = info
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"=== [{p.name}] {info['status']}  elapsed={dt:.0f}s  "
              f"chunks={info.get('chunks')}  V={info.get('vertices')}  E={info.get('hyperedges')}", flush=True)
    print("ALL_CKM_DONE", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
