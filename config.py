"""Project-wide configuration.

All dataset / cache / model locations are configurable with environment variables so
the code does not depend on the original workspace layout.  Relative paths passed to
CLI scripts are resolved against the project root.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

DATA_ROOT = Path(os.environ.get("TLH_DATA_ROOT", str(PROJECT_ROOT / "data")))
CACHE_ROOT = Path(os.environ.get("TLH_CACHE_ROOT", str(PROJECT_ROOT / "caches")))
OUTPUT_ROOT = Path(os.environ.get("TLH_OUTPUT_ROOT", str(PROJECT_ROOT / "outputs")))
MODEL_ROOT = Path(os.environ.get("TLH_MODEL_ROOT", str(PROJECT_ROOT / "models")))

THREE_LAYER_ROOT = Path(os.environ.get("TLH_THREE_LAYER_ROOT", str(DATA_ROOT / "three_layer")))
EHR_CACHE = Path(os.environ.get("TLH_EHR_CACHE", str(CACHE_ROOT / "ehrnoteqa")))
BENCH_CACHE = Path(os.environ.get("TLH_BENCH_CACHE", str(CACHE_ROOT / "bench_medical")))
GRAPHRAG_BENCH_ROOT = Path(
    os.environ.get("TLH_GRAPHRAG_BENCH", str(WORKSPACE_ROOT / "GraphRAG-Benchmark")))

EMB_MODEL_PATH = os.environ.get(
    "TLH_EMB_MODEL", str(WORKSPACE_ROOT / "local_model" / "Qwen3-Embedding-0.6B"))
EMB_DIM = 1024

LLM_BASE_URL = os.environ.get("TLH_LLM_BASE_URL", "http://127.0.0.1:8081/v1")
LLM_MODEL = os.environ.get("TLH_LLM_MODEL", "Qwen3.8-27B")
LLM_API_KEY = os.environ.get("TLH_LLM_API_KEY", "no-need")

SEP = "<SEP>"


def resolve(path: str | os.PathLike, base: Path | None = None) -> Path:
    """Resolve a path; absolute paths are kept, relative paths use project root."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p
    return (base or PROJECT_ROOT) / p


def ensure_parent(path: str | os.PathLike) -> Path:
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p
