"""全局环境设置。

必须在 import transformers / huggingface_hub / spacy 之前被导入，所以由
`modules/__init__.py` 在包初始化时自动加载。
"""
import os

# 本机直连 huggingface.co 会超时（实测 15s 无响应），hf-mirror 正常（~1.1s）。
# 用 setdefault 保留用户显式设置的值。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# fork 出的 DataLoader worker 会各自开 tokenizer 并行池并刷警告
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HF_ENDPOINT = os.environ["HF_ENDPOINT"]
