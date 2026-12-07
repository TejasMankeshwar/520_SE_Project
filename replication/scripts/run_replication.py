"""
run_replication.py
Orchestrates replication experiments for the LANTERN ICSE 2026 paper:
1. Direct Repair baseline (RQ1-R)
2. Greedy Strategy (RQ2-R)
3. Random Strategy (RQ2-R)
4. Reasoning Strategy - LANTERN (RQ1-R, RQ2-R)
5. Ablation w/o Historical Feedback (RQ3-R)

Uses local free LLM (Ollama) or local ExecEval runner with zero paid API requirements.
"""

import os
import sys
import argparse
import subprocess
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LANTERN_DIR = os.path.join(PROJECT_ROOT, "LANTERN")

STRATEGIES = {
    "reasoning": "replication/configs/replicate_reasoning.yaml",
    "greedy": "replication/configs/replicate_greedy.yaml",
    "random": "replication/configs/replicate_random.yaml",
    "direct": "replication/configs/replicate_direct.yaml",
    "nohist": "replication/configs/replicate_nohist.yaml",
}

PROMPT_STRATEGIES = ["baseline", "cot", "few_shot", "role", "decomposition", "combined"]
CLASSIFIER_MODELS = ["none", "rf", "xgb", "ensemble"]

def run_strategy(strategy_name: str, config_path: str, model_name: str, api_base: str, api_key: str, execl_url: str, dataset_path: str = None, prompt_strategy: str = "baseline", restart: bool = False, classifier: str = "none", top_k: int = 3):
    actual_config_path = config_path
    needs_tmp = (dataset_path and os.path.exists(dataset_path)) or (prompt_strategy != "baseline") or (classifier != "none")
    if needs_tmp:
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f)
        if dataset_path and os.path.exists(dataset_path):
            cfg["dataset_path"] = dataset_path
        parts = []
        if classifier != "none":
            parts.append(f"clf_{classifier}")
            cfg.setdefault("classifier", {})["model"] = classifier
            cfg["classifier"]["top_k"] = top_k
        if prompt_strategy != "baseline":
            parts.append(f"prompt_{prompt_strategy}")
            cfg.setdefault("prompt", {})["strategy"] = prompt_strategy
        if parts:
            prefix = "_".join(parts)
            cfg["base_dir"] = f"replication/results/{prefix}_{strategy_name}"
            cfg["name"] = f"{strategy_name}_{prefix}"
        tmp_config_dir = os.path.join(PROJECT_ROOT, "replication", "configs", ".tmp")
        os.makedirs(tmp_config_dir, exist_ok=True)
        actual_config_path = os.path.join(tmp_config_dir, f"{classifier}_{prompt_strategy}_{os.path.basename(config_path)}")
        with open(actual_config_path, "w") as f:
            yaml.safe_dump(cfg, f)

    print(f"\n{'='*70}")
    print(f"STARTING REPLICATION EXPERIMENT: {strategy_name.upper()} (Prompt: {prompt_strategy.upper()} | Classifier: {classifier.upper()} Top-{top_k})")
    print(f"Config: {actual_config_path}")
    print(f"Model: {model_name} | API Base: {api_base}")
    print(f"ExecEval URL: {execl_url}")
    print(f"{'='*70}\n")

    env = os.environ.copy()
    env["API_KEY"] = api_key
    env["API_BASE"] = api_base
    env["MODEL_NAME"] = model_name
    env["EXECL_URL"] = execl_url
    env["PROMPT_STRATEGY"] = prompt_strategy
    env["CLASSIFIER_MODEL"] = classifier
    env["CLASSIFIER_TOP_K"] = str(top_k)
    env["PYTHONPATH"] = LANTERN_DIR + ":" + env.get("PYTHONPATH", "")

    python_bin = sys.executable
    cmd = [python_bin, os.path.join(LANTERN_DIR, "main.py"), "--config", actual_config_path]
    if restart:
        cmd.append("--restart")
    print("Running command:", " ".join(cmd))
    
    proc = subprocess.run(cmd, cwd=PROJECT_ROOT, env=env)
    if proc.returncode != 0:
        print(f"Strategy {strategy_name} exited with code {proc.returncode}")
    else:
        print(f"Strategy {strategy_name} completed successfully!")
    return proc.returncode

def main():
    parser = argparse.ArgumentParser(description="Run LANTERN replication experiment")
    parser.add_argument("--strategy", choices=list(STRATEGIES.keys()) + ["all"], default="reasoning",
                        help="Strategy to run (or 'all' for full comparative suite)")
    parser.add_argument("--prompt_strategy", choices=PROMPT_STRATEGIES, default="baseline",
                        help="Prompting technique to use across Decide, Translate, and Repair")
    parser.add_argument("--classifier", choices=CLASSIFIER_MODELS, default="none",
                        help="Bug-aware target-language classifier (none, rf, xgb, ensemble)")
    parser.add_argument("--top_k", type=int, default=3,
                        help="Top-K candidate languages returned by the classifier")
    parser.add_argument("--restart", action="store_true", help="Restart from iteration 0")
    parser.add_argument("--model", default="qwen2.5-coder:1.5b", help="Model name (Ollama local model or other free model)")
    parser.add_argument("--api_base", default="http://localhost:11434/v1", help="OpenAI-compatible API base URL")
    parser.add_argument("--api_key", default="ollama", help="API key")
    parser.add_argument("--execl_url", default="http://localhost:5005", help="ExecEval URL")
    parser.add_argument("--dataset_path", default=None, help="Optional override for benchmark dataset path")
    args = parser.parse_args()

    targets = list(STRATEGIES.keys()) if args.strategy == "all" else [args.strategy]
    for strat in targets:
        code = run_strategy(strat, STRATEGIES[strat], args.model, args.api_base, args.api_key, args.execl_url, args.dataset_path, args.prompt_strategy, args.restart, args.classifier, args.top_k)
        if code != 0:
            sys.exit(code)

if __name__ == "__main__":
    main()
