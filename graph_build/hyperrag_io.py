"""Minimal HyperRAG prompt/LLM/parsing helpers shared by the graph builders."""
from __future__ import annotations

import ast
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

SEP = " | "
REC = "\n"
DONE = "<|COMPLETE|>"

_HR_PROMPT = PROJECT_ROOT / "hyperrag" / "prompt.py"


def load_hyperrag_prompt() -> dict:
    if not _HR_PROMPT.exists():
        raise SystemExit(f"missing HyperRAG prompt.py: {_HR_PROMPT}")
    tree = ast.parse(_HR_PROMPT.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Subscript):
            sl = node.targets[0].slice
            if isinstance(sl, ast.Constant) and sl.value == "PROMPTS":
                return ast.literal_eval(node.value)
    # fallback: import the vendored prompt module
    import importlib.util
    spec = importlib.util.spec_from_file_location("_hr_prompt", _HR_PROMPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PROMPTS


def split_records(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    return [r for r in re.split(re.escape(REC) + "|" + re.escape(DONE), text) if r.strip()]


def parse_records(text: str) -> dict:
    out = {"entities": [], "low": [], "high": [], "bad": 0}
    for rec in split_records(text):
        m = re.search(r"\((.*)\)", rec, flags=re.S)
        if not m:
            out["bad"] += 1
            continue
        attrs = [a.strip() for a in m.group(1).split(SEP)]
        head = attrs[0].strip('"').strip()
        if head.lower() == "entity" and len(attrs) >= 4:
            out["entities"].append(dict(name=attrs[1].strip('"'), type=attrs[2].strip('"'),
                                        desc=attrs[3].strip('"')))
        elif head.lower() == "low-order hyperedge" and len(attrs) >= 6:
            out["low"].append(dict(
                members=[a.strip('"') for a in attrs[1:-3]],
                desc=attrs[-3].strip('"'), keywords=attrs[-2].strip('"'),
                weight=attrs[-1].strip('"')))
        elif head.lower() == "high-order hyperedge" and len(attrs) >= 7:
            out["high"].append(dict(
                members=[a.strip('"') for a in attrs[1:-4]],
                desc=attrs[-4].strip('"'), generalization=attrs[-3].strip('"'),
                keywords=attrs[-2].strip('"'), weight=attrs[-1].strip('"')))
        else:
            out["bad"] += 1
    return out


class LLM:
    def __init__(self, base_url: str, model: str, api_key: str, no_think: bool,
                 timeout: int, max_tokens: int = 32768, repeat_penalty: float = 1.0):
        from openai import OpenAI
        self.cli = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout, max_retries=1)
        self.model = model
        self.no_think = no_think
        self.max_tokens = max_tokens
        self.repeat_penalty = repeat_penalty

    def __call__(self, prompt: str):
        return self.chat([{"role": "user", "content": prompt}])

    def chat(self, messages: list[dict]):
        kw = dict(model=self.model, messages=messages, max_tokens=self.max_tokens, temperature=0)
        extra = {}
        if self.no_think:
            extra["chat_template_kwargs"] = {"enable_thinking": False}
        if self.repeat_penalty and self.repeat_penalty != 1.0:
            extra["repeat_penalty"] = self.repeat_penalty
        if extra:
            kw["extra_body"] = extra
        t = time.time()
        r = self.cli.chat.completions.create(**kw)
        dt = time.time() - t
        msg = r.choices[0].message
        usage = dict(prompt_tokens=r.usage.prompt_tokens,
                     completion_tokens=r.usage.completion_tokens,
                     finish_reason=r.choices[0].finish_reason)
        return (msg.content or ""), dt, usage
