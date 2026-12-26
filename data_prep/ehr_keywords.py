"""为 EHRNoteQA 的题抽低阶/高阶关键词（沿用 Hyper-RAG 的 keywords_extraction 提示词）。

用法：
    python scripts/ehrnoteqa_keywords.py --subset caches/ehrnoteqa/subset_30.json \
        --out caches/ehrnoteqa/keywords.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import EHR_CACHE, LLM_BASE_URL, LLM_MODEL, resolve  # noqa: E402
from data_prep.bench_keywords import load_prompt  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default=str(EHR_CACHE / "subset_30.json"))
    ap.add_argument("--out", default=str(EHR_CACHE / "keywords.json"))
    ap.add_argument("--base-url", default=LLM_BASE_URL)
    ap.add_argument("--model", default=LLM_MODEL)
    args = ap.parse_args()

    from openai import OpenAI
    cli = OpenAI(base_url=args.base_url, api_key="no-need", timeout=600, max_retries=2)
    prompt = load_prompt()
    qs = json.loads(resolve(args.subset).read_text(encoding="utf-8"))

    out_path = resolve(args.out)
    cache = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    todo = [q for q in qs if q["id"] not in cache]
    print(f"已有 {len(cache)}，待解析 {len(todo)}", flush=True)

    for n, q in enumerate(todo, 1):
        txt = prompt + "\nQuery: " + q["question"]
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
                cache[q["id"]] = dict(ll=[str(x) for x in obj.get("low_level_keywords", [])],
                                      hl=[str(x) for x in obj.get("high_level_keywords", [])])
                print(f"  [{n}/{len(todo)}] {q['id']} ll={cache[q['id']]['ll'][:4]} "
                      f"hl={cache[q['id']]['hl'][:4]}", flush=True)
                break
            except Exception as e:
                time.sleep(3 * (attempt + 1))
        out_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {out_path}（{len(cache)} 条）")


if __name__ == "__main__":
    main()
