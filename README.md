# Three_layer_HyperRAG

Clean execution code for the three-layer CKM / HyperRAG project. It contains the
final graph-building, path-scoring, retrieval and evaluation scripts for:

1. **Three-layer CKM 32 questions** (`three_layer/`)
2. **EHRNoteQA 200 multiple-choice questions** (`ehrnoteqa/`)
3. **GraphRAG-Bench medical** (`graphrag_bench/`)
4. **Trained path scorers (MLP-DDE / K-HNN)** (`scorer/`, `common/`, `models/`)

Only code is included; datasets, model checkpoints, caches and result files are
generated or supplied by the user.

## Environment

Reuse the existing `DynKGRAG` conda environment (or install `requirements.txt`
into any Python environment):

```bash
pip install -r requirements.txt
```

`hyperrag/` and `hyperdb/` are vendored in this repository:
- `hyperrag/` is the original HyperRAG query/build implementation used for
  `_build_entity_query_context`, `_build_relation_query_context`,
  `graph_query`, and the `HyperRAG` database builder.
- `hyperdb/` is the HypergraphDB dependency.
- `aioboto3` is optional and only needed for unused AWS Bedrock helpers.

The local LLM service (configured with `llama-server` on port 8081) and the
local embedding model `Qwen3-Embedding-0.6B` are external runtime dependencies
and must be started/supplied by the user.

## Input layout and configuration

All paths are configurable with environment variables (`config.py`):

| Variable | Default | Meaning |
|---|---|---|
| `TLH_DATA_ROOT` | `./data` | top-level input data |
| `TLH_CACHE_ROOT` | `./caches` | intermediate graph / keyword caches |
| `TLH_OUTPUT_ROOT` | `./outputs` | generated deliveries and evaluation outputs |
| `TLH_MODEL_ROOT` | `./models` | trained scorer checkpoints |
| `TLH_THREE_LAYER_ROOT` | `$TLH_DATA_ROOT/three_layer` | `Patient_database/`, `CKM_database/`, `processed/`, `files/` |
| `TLH_EHR_CACHE` | `$TLH_CACHE_ROOT/ehrnoteqa` | `subset_200.json`, `raw_200.jsonl`, `keywords_200.json` |
| `TLH_BENCH_CACHE` | `$TLH_CACHE_ROOT/bench_medical` | `graph.json`, `chunks.json` |
| `TLH_GRAPHRAG_BENCH` | `../GraphRAG-Benchmark` | GraphRAG-Benchmark repository (questions/corpus) |
| `TLH_EMB_MODEL` | `../local_model/Qwen3-Embedding-0.6B` | local embedding model path |
| `TLH_LLM_BASE_URL` | `http://127.0.0.1:8081/v1` | OpenAI-compatible local LLM endpoint |
| `TLH_LLM_MODEL` | `Qwen3.8-27B` | model name |
| `TLH_LLM_API_KEY` | `no-need` | API key |

All CLI paths are resolved against the project root when relative; absolute
paths are also accepted.

## Project layout

```
Three_layer_HyperRAG/
├── config.py
├── common/                    # embedding wrapper, struct_features, shared scoring helpers
├── hyperrag/                  # vendored original HyperRAG implementation
├── hyperdb/                   # vendored HypergraphDB
├── graph_build/
│   ├── build_hyperrag_db.py   # HyperRAG per-document DB builder (guidelines/patients)
│   ├── build_hypergraph.py    # HyperRAG-style graph extraction + merge (graph.json)
│   ├── hyperrag_io.py         # prompt loader / record parser / LLM wrapper
│   ├── umls_links.py          # Chinese entity -> UMLS concept/CUI linking + cards
│   └── normalize_umls_links.py
├── data_prep/
│   ├── ehr_chunk.py           # EHRNoteQA discharge-summary chunking
│   ├── ehr_build_graph.py     # EHR chunk-level extraction
│   ├── ehr_keywords.py        # EHR LL/HL keyword cache
│   └── bench_keywords.py      # GraphRAG-Bench LL/HL keyword cache
├── scorer/train.py            # train MLP(DDE) / K-HNN path scorer
├── three_layer/
│   ├── core.py                # layered/flat pools, HyperRAG two-route retrieval, UMLS cards
│   ├── budget.py              # format_budget / layer budgets
│   ├── graph_baseline.py      # HyperRAG graph_query baseline
│   ├── retrieve.py            # 32-question retrieval (hyper/graph × layered/flat)
│   ├── path_scorer.py         # path enumeration + trained scorer + token caps
│   ├── answer_judge.py        # answer generation / judge
│   ├── coverage.py            # cue-based layer evidence coverage
│   ├── budget_compare.py      # budget comparison
│   └── generate_questions.py  # 32-question generation
├── ehrnoteqa/
│   ├── builder.py             # original HyperRAG two-route builder (merged struct)
│   ├── graph_query.py         # strict original HyperRAG graph_query baseline
│   ├── path_scorer.py         # main path scorer (DDE / K-HNN) + second budget caps
│   ├── graph_path_scorer.py   # graph_query + path scorer ablation
│   ├── builder_nopath.py      # no-scorer arity ordering ablation
│   ├── timeline.py            # prepend record timeline
│   ├── mc_eval.py             # strict 5-choice evaluation
│   └── ablation_metrics.py    # deterministic auxiliary metrics
└── graphrag_bench/
    ├── retrieve.py            # two-route recall + path enum + relation statements + sentence MMR
    ├── generate.py            # unified answer generation
    ├── eval_local.py          # local CR/ER evaluation
    ├── eval4.py               # CR/ER/ROUGE-L/AC evaluation (official metrics)
    ├── run_hyperrag.py        # official HyperRAG query baseline
    └── Evaluation/            # vendored official GraphRAG-Bench metric code
```

## Reproduce pipelines

### 1. Three-layer CKM (32 questions)

```bash
# Build guideline/patient HyperRAG databases (one DB per document)
python graph_build/build_hyperrag_db.py \
  --src "$TLH_THREE_LAYER_ROOT/files/guidelines" \
  --db  "$TLH_THREE_LAYER_ROOT/CKM_database"
python graph_build/build_hyperrag_db.py \
  --src "$TLH_THREE_LAYER_ROOT/files/patient/患者病例" \
  --db  "$TLH_THREE_LAYER_ROOT/Patient_database"

# Build UMLS links/cards
python graph_build/umls_links.py --out-dir "$TLH_THREE_LAYER_ROOT/processed"
python graph_build/normalize_umls_links.py

# Retrieval (4 modes: hyper/graph × layered/flat)
python three_layer/retrieve.py --out-dir "$TLH_OUTPUT_ROOT/three_layer/newq_retrieval"

# Main path scorer (DDE or K-HNN), optional --answer
python three_layer/path_scorer.py --variant dde \
  --raw "$TLH_OUTPUT_ROOT/three_layer/newq_retrieval/raw_results_new.json" \
  --scorer-dir "$TLH_MODEL_ROOT" --out-root "$TLH_OUTPUT_ROOT/three_layer/newq_path_scorer"
python three_layer/path_scorer.py --variant khnn \
  --raw "$TLH_OUTPUT_ROOT/three_layer/newq_retrieval/raw_results_new.json" \
  --scorer-dir "$TLH_MODEL_ROOT" --out-root "$TLH_OUTPUT_ROOT/three_layer/newq_path_scorer"

# Coverage and answer/judge
python three_layer/coverage.py
python three_layer/answer_judge.py --raw "$TLH_OUTPUT_ROOT/three_layer/newq_retrieval/raw_results_new.json"
```

### 2. EHRNoteQA 200

```bash
# Data preparation (if starting from raw EHRNoteQA jsonl)
python data_prep/ehr_chunk.py --src "$TLH_DATA_ROOT/ehrnoteqa/EHRNoteQA_processed.jsonl" \
  --out "$TLH_EHR_CACHE/chunks_800.json"
python data_prep/ehr_build_graph.py --data "$TLH_DATA_ROOT/ehrnoteqa/sections.json" \
  --out-dir "$TLH_EHR_CACHE"
python data_prep/ehr_keywords.py --subset "$TLH_EHR_CACHE/subset_200.json" \
  --out "$TLH_EHR_CACHE/keywords_200.json"

# HyperRAG original two-route builder -> struct
python ehrnoteqa/builder.py \
  --out "$TLH_OUTPUT_ROOT/ehrnoteqa/ret200_hyperrag_builder.json"

# Main path scorer (DDE / K-HNN) with second budget caps (10 entities / 10 edges / token caps)
python ehrnoteqa/path_scorer.py --device cpu
python ehrnoteqa/timeline.py \
  --delivery "$TLH_OUTPUT_ROOT/ehrnoteqa/ret200_hyperrag_path_mlp_dde.json" \
  --subset "$TLH_EHR_CACHE/subset_200.json" \
  --out "$TLH_OUTPUT_ROOT/ehrnoteqa/ret200_hyperrag_path_mlp_dde_timeline.json"
python ehrnoteqa/mc_eval.py \
  --delivery "$TLH_OUTPUT_ROOT/ehrnoteqa/ret200_hyperrag_path_mlp_dde_timeline.json" \
  --out "$TLH_OUTPUT_ROOT/ehrnoteqa/mc200_path_dde.json" \
  --prompt-style strict --workers 2

# Ablations
python ehrnoteqa/builder_nopath.py
python ehrnoteqa/graph_query.py --device cpu
python ehrnoteqa/graph_path_scorer.py --variants mlp_dde --device cpu
python ehrnoteqa/ablation_metrics.py
```

### 3. GraphRAG-Bench medical

```bash
# Build graph (HyperRAG extraction chain) and keywords
python graph_build/build_hypergraph.py --subset medical --workers 2 \
  --out-dir "$TLH_BENCH_CACHE"
python data_prep/bench_keywords.py --ids-file "$TLH_OUTPUT_ROOT/bench_cr_sub200_ids.json" \
  --cache "$TLH_OUTPUT_ROOT/ll_hl_keywords.json"

# Main retrieval (formula or trained scorer), generation and evaluation
python graphrag_bench/retrieve.py \
  --ids-file "$TLH_OUTPUT_ROOT/bench_cr_sub200_ids.json" \
  --out "$TLH_OUTPUT_ROOT/final_cr_sub200.json"
python graphrag_bench/generate.py \
  --data "$TLH_OUTPUT_ROOT/final_cr_sub200.json" \
  --out "$TLH_OUTPUT_ROOT/final_cr_sub200.gen.json" --prompt standard_norefuse
python graphrag_bench/eval4.py \
  --data "$TLH_OUTPUT_ROOT/final_cr_sub200.gen.json" \
  --out "$TLH_OUTPUT_ROOT/bench_eval4_cr.txt" --metrics cr,er,rouge,ac --workers 2

# Trained scorer variant
python graphrag_bench/retrieve.py \
  --rank mlp --scorer "$TLH_MODEL_ROOT/model_medical_khnn_local_cross_sh.pt" \
  --scorer-struct khnn_local \
  --ids-file "$TLH_OUTPUT_ROOT/bench_cr_sub200_ids.json" \
  --out "$TLH_OUTPUT_ROOT/final_cr_sub200_mlp.json"

# Official HyperRAG baseline
python graphrag_bench/run_hyperrag.py \
  --ids-file "$TLH_OUTPUT_ROOT/bench_cr_sub200_ids.json" \
  --out "$TLH_OUTPUT_ROOT/bench_hyperrag_sub200.json"
```

### 4. Train the path scorers

The two evaluated scorers are trained on GraphRAG-Bench CR 300 `--struct`
variants with same-hop cross-question negatives:

```bash
export PYTHONHASHSEED=0
# MLP (DDE)
python scorer/train.py --struct dde --cross-neg 3 --cross-same-hop \
  --model-out "$TLH_MODEL_ROOT/model_medical_cross_sh.pt"
# K-HNN local
python scorer/train.py --struct khnn_local --cross-neg 3 --cross-same-hop \
  --model-out "$TLH_MODEL_ROOT/model_medical_khnn_local_cross_sh.pt"
```

`scorer/train.py` reads the CR 509 ids / keyword cache and the GraphRAG-Bench
medical graph; pass `--graph`, `--qfile`, `--all-ids`, `--kw-cache` and
`--emb-cache` to override the configured defaults.

## Notes on evaluation protocol

- EHRNoteQA main method: HyperRAG two-route merged candidates -> path enumeration
  (`seed -> e1 -> member -> e2`, <=2 hops) -> trained edge/path scorer -> delivery
  caps sources <= 3200 tokens, hyperedges <= 10 and description <= 3200 tokens,
  entities <= 10, no sentence MMR.
- Three-layer: layered mode applies the per-layer token/10-10 caps; flat mode
  applies one global set of caps; no sentence MMR.
- GraphRAG-Bench: relation statements + sentence-level MMR, unified 28k-char
  generation window and `standard_norefuse` prompt.
- `ehrnoteqa/path_scorer.py` and `three_layer/path_scorer.py` default to
  `$TLH_MODEL_ROOT` for checkpoints; pass `--scorer-dir` / `--scorer` as needed.
