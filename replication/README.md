# LANTERN Replication & Visual Studio Guide

Reproduction pipeline and interactive browser UI for the ICSE 2026 paper:
**"Unlocking LLM Repair Capabilities Through Cross-Language Translation and Multi-Agent Refinement"** (Luo et al., 2026).

---

## Quick Start from Scratch (Browser UI)

Open **3 terminal tabs** in the project root (`/Users/.../520_SE_Project`):

### Terminal 1 — Start Ollama (Local LLM)
```bash
ollama serve
```
*(Verify the default model is pulled: `ollama list` → should show `qwen2.5-coder:1.5b`. If missing, run `ollama pull qwen2.5-coder:1.5b`. Optional stronger model: `ollama pull qwen2.5-coder:7b`.)*

### Terminal 2 — Start Local ExecEval Server (Port `5005`)
```bash
source .venv/bin/activate
python replication/scripts/local_exec_eval.py 5005
```

### Terminal 3 — Start the Web Dashboard (Port `8080`)
```bash
source .venv/bin/activate
python replication/scripts/web_dashboard.py 8080
```

Then open **[http://localhost:8080](http://localhost:8080)** in **Google Chrome**:
1. Check that **Ollama Engine** and **ExecEval Runtime (:5005)** at the top right are green.
2. In **Pipeline Runner**, pick a strategy (e.g. `Reasoning Strategy (LANTERN)`) and a dataset (e.g. `apr_subset_3` for a ~1-minute run, or `apr_subset_22`), then click **Run Pipeline**.
3. Click **Inspect Execution Flowchart →** (or the **Pipeline Flowchart** tab) to see:
   - **What the issue was** (original language, error type, failing test case) vs. **what removed the bug** (line-by-line `+`/`-` diff).
   - Every pipeline stage (`Initial Bug` → `Iter 0` → `Decide` → `Translate` → `Repair` → `Back-Trans` → `Re-Eval` → `Final Outcome`) with **Prev/Next/Auto-Play** walkthrough.

---

## 1. Environment & Language Runtimes

Always use the `.venv` virtual environment (not conda `base`):
```bash
source .venv/bin/activate
```

`local_exec_eval.py` natively supports all 11 benchmark languages when their compilers/runtimes are installed:
- **Ready out of the box on macOS**: `Python`, `C`, `C++`, `Java`, `JavaScript (Node.js)`, `Ruby`
- **Optional (install via Homebrew to evaluate locally)**:
  ```bash
  brew install go rust kotlin php mono
  ```

---

## 2. Benchmark Subsets

- `replication/data/apr_mini_2`: 2 bugs (ultra-fast smoke test)
- `replication/data/apr_subset_3`: 3 bugs (`C++`, `C`, `Python` — ~1 minute)
- `replication/data/apr_subset_22`: 22 bugs (2 per language)
- `replication/data/apr_subset_33`: 33 bugs (3 per language)
- `replication/data/apr_subset_55`: 55 bugs (5 per language)
- `LANTERN/dataset/apr`: Full 5,068-bug xCodeEval dataset

Generate a custom stratified subset anytime:
```bash
.venv/bin/python replication/scripts/create_subset.py --per_lang 3 --output_path replication/data/apr_subset_33
```

---

## 3. Running Strategies via CLI (Optional)

You can also run any strategy directly from the terminal (with Ollama and `local_exec_eval.py 5005` running):

| Strategy | YAML Config | Research Question | Description |
|---|---|---|---|
| **Direct Repair** | `replication/configs/replicate_direct.yaml` | **RQ1-R** | Direct LLM repair without cross-language translation |
| **Greedy Selection** | `replication/configs/replicate_greedy.yaml` | **RQ2-R** | Selects target languages ordered by historical pass rate |
| **Random Selection** | `replication/configs/replicate_random.yaml` | **RQ2-R** | Random selection among unattempted target languages |
| **Reasoning (LANTERN)** | `replication/configs/replicate_reasoning.yaml` | **RQ1-R, RQ2-R** | Dynamic LLM reasoning with bug features & history |
| **w/o Historical Feedback** | `replication/configs/replicate_nohist.yaml` | **RQ3-R** | Ablation: reasoning without historical retrieval |

```bash
.venv/bin/python replication/scripts/run_replication.py --strategy reasoning
.venv/bin/python replication/scripts/run_replication.py --strategy direct
.venv/bin/python replication/scripts/run_replication.py --strategy greedy
.venv/bin/python replication/scripts/run_replication.py --strategy random
.venv/bin/python replication/scripts/run_replication.py --strategy nohist
```

---

## 4. Evaluating Metrics

Print the summary table across all completed runs in `replication/results/`:
```bash
.venv/bin/python replication/scripts/evaluate_metrics.py --results_dir replication/results --k 3
```
See [`replication/METRICS_ANALYSIS.md`](METRICS_ANALYSIS.md) for metric definitions and hardware/model benchmark expectations.


---

## Reproducing the Final Project Report (Tables, Stats, and Figures)

All metrics, Mann–Whitney U / Cliff's $\delta$ significance tests, and Figures in `report/CS520_Final_Report.tex` are generated directly from the saved artifacts in `replication/results/`:

```bash
python3 replication/scripts/generate_report_artifacts.py
cd report
pdflatex CS520_Final_Report.tex && bibtex CS520_Final_Report && pdflatex CS520_Final_Report.tex && pdflatex CS520_Final_Report.tex
```

Outputs are written to `report/metrics_summary.json`, `report/figures/`, and `report/CS520_Final_Report.pdf`.
