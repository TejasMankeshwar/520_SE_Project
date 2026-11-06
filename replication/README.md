# LANTERN Replication Guide

This directory contains the complete reproduction pipeline for the ICSE 2026 paper:
**"Unlocking LLM Repair Capabilities Through Cross-Language Translation and Multi-Agent Refinement"** (Luo et al., 2026).

---

## 1. Setup & Environment (100% Free & Local)

### Virtual Environment
We use a lightweight Python 3.10 virtual environment configured with `uv`:
```bash
source .venv/bin/activate
```

Dependencies installed:
- `datasets` (xCodeEval APR benchmark)
- `pyyaml`, `pandas`, `scikit-learn`, `requests`, `jsonlines`, `tqdm`
- `openai==0.28.1` (protocol compatibility with LANTERN pipeline)
- `promptsource` (Jinja2 prompt templating)

### Free Local LLM Runtime (Ollama)
The pipeline is pre-configured to run with local models via Ollama with zero paid API costs:
- **Default model**: `qwen2.5-coder:1.5b` (lightweight, fits easily in 8GB RAM, fast code repair & translation)
- **Local API endpoint**: `http://localhost:11434/v1`

To verify or change model:
```bash
ollama list
# Optional larger local model if desired:
# ollama pull qwen2.5-coder:7b
```

### Local Test Execution Engine (`local_exec_eval.py`)
To avoid Docker installation requirements and macOS AirPlay port 5000 conflicts, we built a native local runner emulating ExecEval on port 5005:
```bash
python replication/scripts/local_exec_eval.py 5005 &
export EXECL_URL=http://localhost:5005
```
It tests code against benchmark hidden unit tests and evaluates output correctness.

---

## 2. Benchmark Subsets (Addressing Proposal Computational Constraints)

The original xCodeEval benchmark contains 5,068 bugs across 11 programming languages:
`C`, `C#`, `C++`, `Go`, `Java`, `Javascript`, `Kotlin`, `PHP`, `Python`, `Ruby`, `Rust`.

To address computational constraints (as proposed in `520_ProjectProposal.pdf`):
- `replication/data/apr_subset_22`: 2 bugs per language (22 bugs total) covering diverse bug outcomes.
- `replication/data/apr_subset_55`: 5 bugs per language (55 bugs total) covering diverse difficulty ratings and error categories.
- `LANTERN/dataset/apr`: Full 5,068 bugs dataset.

To generate new custom stratified subsets:
```bash
python replication/scripts/create_subset.py --per_lang 3 --output_path replication/data/apr_subset_33
```

---

## 3. Running the Replication Strategies (Replication RQs)

Each strategy is configured via a dedicated YAML file:

| Strategy | YAML Config | Research Question | Description |
|---|---|---|---|
| **Direct Repair** | `replication/configs/replicate_direct.yaml` | **RQ1-R** | Direct LLM repair on source code without cross-language translation |
| **Greedy Selection** | `replication/configs/replicate_greedy.yaml` | **RQ2-R** | Selects target languages ordered by historical pass rate |
| **Random Selection** | `replication/configs/replicate_random.yaml` | **RQ2-R** | Random selection among unattempted target languages |
| **Reasoning (LANTERN)** | `replication/configs/replicate_reasoning.yaml` | **RQ1-R, RQ2-R** | Dynamic LLM reasoning with bug features and historical feedback |
| **w/o Historical Feedback** | `replication/configs/replicate_nohist.yaml` | **RQ3-R** | Ablation: Reasoning about bug without historical retrieval |

### Running via the unified runner:
```bash
# 1. Run LANTERN Reasoning Strategy:
python replication/scripts/run_replication.py --strategy reasoning

# 2. Run Greedy Selection Strategy:
python replication/scripts/run_replication.py --strategy greedy

# 3. Run Random Selection Strategy:
python replication/scripts/run_replication.py --strategy random

# 4. Run Direct Repair Baseline:
python replication/scripts/run_replication.py --strategy direct

# 5. Run Ablation (No History):
python replication/scripts/run_replication.py --strategy nohist
```

---

## 4. Evaluating Metrics

Compute `Pass@10`, `MAP@k`, `NDCG@k`, `Precision@k`, `Recall@k`, and `F1@k`:
```bash
python replication/scripts/evaluate_metrics.py --results_dir replication/results --k 3
```
