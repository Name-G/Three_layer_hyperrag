"""Local embedding model wrapper.

Loads the configured SentenceTransformer model locally (no HTTP embedding
endpoint).  The embedding dimension must match the configured vector stores.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import torch

from common import env  # noqa: F401

logger = logging.getLogger(__name__)

# .../GuoRui/DynKGRAG/modules/embedder.py -> parents[2] == .../GuoRui
from config import EMB_MODEL_PATH as _CFG_EMB_MODEL
DEFAULT_MODEL_PATH = os.environ.get("DYN_EMB_MODEL", os.environ.get("TLH_EMB_MODEL", _CFG_EMB_MODEL))

EMB_DIM = 1024


class Embedder:
    """Lazily loaded sentence encoder with in-process caching."""

    _cache: dict = {}

    def __init__(self,
                 model_path: str = DEFAULT_MODEL_PATH,
                 device: Optional[str] = None,
                 batch_size: int = 32):
        model_path = model_path or DEFAULT_MODEL_PATH
        self.model_path = model_path
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if model_path in Embedder._cache:
            self.model = Embedder._cache[model_path]
            return

        from sentence_transformers import SentenceTransformer

        logger.info("加载嵌入模型 %s -> %s", model_path, self.device)
        self.model = SentenceTransformer(model_path, device=self.device)
        # sentence-transformers 6.x 把该方法改名了，旧名仍在但会告警
        get_dim = (getattr(self.model, "get_embedding_dimension", None)
                   or self.model.get_sentence_embedding_dimension)
        dim = get_dim()
        if dim != EMB_DIM:
            # 让问题在加载时就炸掉，而不是等到向量库维度对不上
            raise ValueError(
                f"{model_path} 输出维度是 {dim}，期望 {EMB_DIM}；"
                "下游向量库按 1024 建库，维度不符会导致检索静默失效。"
            )
        Embedder._cache[model_path] = self.model

    def encode(self,
               texts: Sequence[str],
               prompt_name: Optional[str] = None,
               normalize: bool = True) -> np.ndarray:
        """Encode texts into a float32 array of shape [n, 1024]."""
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            return np.zeros((0, EMB_DIM), dtype=np.float32)

        kwargs = {"batch_size": self.batch_size, "normalize_embeddings": normalize}
        if prompt_name:
            # prompt_name 查的是模型自带的 prompts 表；模型卡里没有该 key 时忽略，
            # 而不是退化成把字面量拼到文本前面。
            prompts = getattr(self.model, "prompts", None) or {}
            if prompt_name in prompts:
                kwargs["prompt_name"] = prompt_name

        vecs = self.model.encode(list(texts), convert_to_numpy=True, **kwargs)
        return vecs.astype(np.float32)

    def encode_one(self, text: str, prompt_name: Optional[str] = None) -> np.ndarray:
        return self.encode([text], prompt_name=prompt_name)[0]

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity between two normalized vectors."""
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 0.0
        return float(np.dot(a, b) / denom)
