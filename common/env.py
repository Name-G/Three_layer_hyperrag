"""Global environment setup.

Loaded automatically when the package initializes so environment variables are
set before optional ML libraries are imported.
"""
import os

# 本机直连 huggingface.co 会超时（实测 15s 无响应），hf-mirror 正常（~1.1s）。
# 用 setdefault 保留用户显式设置的值。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# fork 出的 DataLoader worker 会各自开 tokenizer 并行池并刷警告
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HF_ENDPOINT = os.environ["HF_ENDPOINT"]
