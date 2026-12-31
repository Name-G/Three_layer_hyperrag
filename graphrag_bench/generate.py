"""Generate answers from delivered contexts with one shared QA prompt.

All compared retrieval methods use the same prompt template and model so that
evaluation measures the delivered context rather than generation-prompt
differences.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from config import OUTPUT_ROOT, resolve  # noqa: E402
from common.run_spec import add_dataset_args, output_file, validate_dataset_size  # noqa: E402

SYSTEM_PROMPT = """
---Role---
You are a helpful assistant responding to user queries.

---Goal---
Generate direct and concise answers based strictly on the provided Knowledge Base.
Respond in plain text without explanations or formatting.
Maintain conversation continuity and use the same language as the query.
If the answer is unknown, respond with "I don't know".

---Knowledge Base---
{context_data}

---Question---
{question}

---Answer---
"""


def load_hyperrag_prompt() -> str:
    """Load the response prompt template from the bundled prompt module."""
    import ast
    p = Path(__file__).resolve().parent.parent / "hyperrag" / "prompt.py"
    try:
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
                sl = node.targets[0].slice
                if isinstance(sl, ast.Constant) and sl.value == "rag_response":
                    return ast.literal_eval(node.value)
    except Exception:
        pass
    return ("---Role---\nYou are a helpful assistant responding to questions about data "
            "in the tables provided.\n---Goal---\nGenerate a response of the target length "
            "and format that responds to the user's question, summarizing all information in "
            "the input data tables appropriate for the response length and format, and "
            "incorporating any relevant general knowledge.\nIf you don't know the answer, "
            "just say so. Do not make anything up.\n---Target response length and format---\n"
            "{response_type}\n---Data tables---\n{context_data}\n")


# 与 SYSTEM_PROMPT 完全一致，只删掉"不知道就说 I don't know"这一句，
# 用来单独量化拒答约束的影响（其他措辞一字未动）。
SYSTEM_PROMPT_NOREFUSE = SYSTEM_PROMPT.replace(
    'If the answer is unknown, respond with "I don\'t know".\n', "")

# 与 NOREFUSE 完全一致，只额外加一条**统一**的长度约束（所有框架都一样）。
# 目的：扣掉"答案长度"这个混杂变量——金标中位 117 字符，而模型平均写 335。
SYSTEM_PROMPT_SHORT = SYSTEM_PROMPT_NOREFUSE.replace(
    "Respond in plain text without explanations or formatting.",
    "Respond in plain text without explanations or formatting.\n"
    "Answer in at most two sentences, about 150 characters in total. "
    "Do not repeat the question, do not add background, caveats, or examples.",
)


# 只约束「内容来源」，不约束长度：答案里出现的每一句都必须能由交付内容直接支撑，
# 不允许补充背景、机制、临床建议、例子等交付里没写的叙述。
# 与 standard_short 的区别：那个是限长度（治标），这个是限内容（治本）。
SYSTEM_PROMPT_CONTENTONLY = """
---Role---
You are a careful medical question answering assistant.

---Goal---
Answer the question using ONLY the facts written in the Knowledge Base below.

Rules:
- Build the answer from the Knowledge Base: every claim you make must trace back to a sentence in it.
- Do not add background, causes, mechanisms, advice, examples, or general explanation that the Knowledge Base does not state.
- Do not introduce any entity, number, or fact that does not appear in the Knowledge Base.
- Do not restate the question, and do not talk about the Knowledge Base itself.
- If the Knowledge Base covers only part of the question, answer that part and do not speculate about the rest.
- Answer directly, in a few sentences.
- Only if the Knowledge Base has nothing relevant at all, respond exactly with "I don't know".

---Knowledge Base---
{context_data}

---Question---
{question}

---Answer---
"""


class LLM:
    def __init__(self, base_url: str, model: str, api_key: str, timeout: int,
                 max_tokens: int):
        from openai import OpenAI
        self.cli = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=2)
        self.model, self.max_tokens = model, max_tokens
        self.lock = threading.Lock()
        self.calls = 0

    def ask(self, prompt: str, system: str | None = None) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        last = None
        for attempt in range(4):
            try:
                r = self.cli.chat.completions.create(
                    model=self.model, messages=msgs,
                    temperature=0, max_tokens=self.max_tokens,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False},
                                "repeat_penalty": 1.1})
                with self.lock:
                    self.calls += 1
                return (r.choices[0].message.content or "").strip()
            except Exception as e:      # 服务重启 / 503 / 连接抖动
                last = e
                time.sleep(5 * (attempt + 1))
        raise last


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="", help="Output JSON path (default includes dataset identity)")
    ap.add_argument("--base-url", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--model", default="Qwen3.8-27B")
    ap.add_argument("--api-key", default="no-need")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids-file", default=None, help="只处理这些题号")
    ap.add_argument("--overwrite", action="store_true",
                    help="即使已有 generated_answer 也重新生成（统一口径时必须开）")
    ap.add_argument("--prompt", choices=["standard", "standard_norefuse", "standard_short",
                                        "content_only", "hyperrag"],
                    default="standard",
                    help="standard=shared RAG prompt; standard_norefuse=without refusal sentence; "
                         "standard_short=short version; content_only=use delivered facts only; "
                         "hyperrag=use the bundled response template")
    ap.add_argument("--response-type", default="Multiple Paragraphs",
                    help="Response length/format argument for the bundled response template")
    ap.add_argument("--ctx-chars", type=int, default=28000,
                    help="Maximum context characters passed to the generation prompt")
    add_dataset_args(ap)
    args = ap.parse_args()

    items = json.loads(resolve(args.data).read_text(encoding="utf-8"))
    validate_dataset_size(args, len(items), "records in data file")
    out_path = resolve(args.out) if args.out else output_file(OUTPUT_ROOT / "graphrag_bench", args, "generated")
    if args.ids_file:
        want = [x["id"] for x in json.loads(Path(args.ids_file).read_text(encoding="utf-8"))]
        order = {qid: i for i, qid in enumerate(want)}
        items = sorted((it for it in items if it["id"] in order),
                       key=lambda it: order[it["id"]])
    if args.limit:
        items = items[:args.limit]
    llm = LLM(args.base_url, args.model, args.api_key, args.timeout, args.max_tokens)
    t0 = time.time()

    def run(it):
        if not args.overwrite and (it.get("generated_answer") or "").strip():
            return it
        ctx = (it.get("context") or "")[:args.ctx_chars]
        if args.prompt == "hyperrag":
            system = load_hyperrag_prompt().format(
                response_type=args.response_type, context_data=ctx)
            ans = llm.ask(it["question"], system=system)
        elif args.prompt == "standard_short":
            prompt = SYSTEM_PROMPT_SHORT.format(context_data=ctx, question=it["question"])
            ans = llm.ask(prompt)
        elif args.prompt == "content_only":
            prompt = SYSTEM_PROMPT_CONTENTONLY.format(context_data=ctx, question=it["question"])
            ans = llm.ask(prompt)
        elif args.prompt == "standard_norefuse":
            prompt = SYSTEM_PROMPT_NOREFUSE.format(context_data=ctx, question=it["question"])
            ans = llm.ask(prompt)
        else:
            prompt = SYSTEM_PROMPT.format(context_data=ctx, question=it["question"])
            ans = llm.ask(prompt)
        return {**it, "generated_answer": ans}

    part = out_path.with_suffix(f".{args.prompt}.partial.jsonl")
    done = {}
    if args.overwrite and part.exists():
        part.unlink()          # 统一口径重算时不沿用旧答案
    if part.exists():
        for line in part.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done[r["id"]] = r
            except Exception:
                pass
        print(f"已有逐题结果 {len(done)} 条，跳过", flush=True)

    lock = threading.Lock()

    def run_cached(it):
        if it["id"] in done:
            return done[it["id"]]
        r = run(it)
        with lock:
            with part.open("a", encoding="utf-8") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return r

    out = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, r in enumerate(ex.map(run_cached, items), 1):
            out.append(r)
            print(f"  [{i}/{len(items)}] {r['id']} 答案 {len(r.get('generated_answer',''))} 字符 "
                  f"{time.time()-t0:.0f}s", flush=True)

    p = out_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已写 {p}（{len(out)} 题，生成调用 {llm.calls} 次）")


if __name__ == "__main__":
    main()
