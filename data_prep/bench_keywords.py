"""为指定题号批量解析低阶/高阶关键词，写入共享缓存。

两路召回依赖这个缓存；没有关键词的题会退化成"两路都用问题文本"，等于没有两路。
缓存只增不减，已解析的题会跳过。

用法：
    python scripts/parse_keywords.py --ids-file outputs/bench_fr_ids.json \
        --cache outputs/ll_hl_keywords.json
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import (  # noqa: E402
    GRAPHRAG_BENCH_ROOT, LLM_BASE_URL, LLM_MODEL, OUTPUT_ROOT, resolve,
)


def load_prompt() -> str:
    import ast
    p = ROOT / "hyperrag" / "prompt.py"
    tree = ast.parse(p.read_text(encoding="utf-8"))
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Subscript):
            sl = n.targets[0].slice
            if isinstance(sl, ast.Constant) and sl.value == "keywords_extraction":
                return ast.literal_eval(n.value)
    raise SystemExit("找不到 keywords_extraction 提示词")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--subset", default="medical")
    ap.add_argument("--cache", default=str(OUTPUT_ROOT / "ll_hl_keywords.json"))
    ap.add_argument("--bench-root", default=str(GRAPHRAG_BENCH_ROOT))
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    args = ap.parse_args()

    cache_path = resolve(args.cache)
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    qs = {q["id"]: q for q in json.loads(
        (Path(args.bench_root) / "Datasets" / "Questions" / f"{args.subset}_questions.json").read_text())}
    want = [x["id"] for x in json.loads(resolve(args.ids_file).read_text(encoding="utf-8"))]
    todo = [i for i in want if i in qs and i not in cache]
    print(f"缓存 {len(cache)} 条；目标 {len(want)} 题；待解析 {len(todo)}", flush=True)
    if not todo:
        return

    from openai import OpenAI
    cli = OpenAI(base_url=args.base_url, api_key="no-need", timeout=600, max_retries=2)
    prompt = load_prompt()
    lock = threading.Lock()
    t0 = time.time()
    for n, qid in enumerate(todo, 1):
        txt = prompt + "\nQuery: " + qs[qid]["question"]
        for attempt in range(4):
            try:
                r = cli.chat.completions.create(
                    model=args.model, messages=[{"role": "user", "content": txt}],
                    temperature=0, max_tokens=512,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False},
                                "repeat_penalty": 1.1})
                raw = (r.choices[0].message.content or "").strip()
                raw = raw[raw.find("{"): raw.rfind("}") + 1]
                obj = json.loads(raw)
                with lock:
                    cache[qid] = dict(ll=[str(x) for x in obj.get("low_level_keywords", [])],
                                      hl=[str(x) for x in obj.get("high_level_keywords", [])])
                break
            except Exception:
                time.sleep(3 * (attempt + 1))
        if n % 25 == 0:
            cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"  {n}/{len(todo)}  {time.time()-t0:.0f}s", flush=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {cache_path}（{len(cache)} 条）")


if __name__ == "__main__":
    main()
