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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LANTERN_DIR = os.path.join(PROJECT_ROOT, "LANTERN")

STRATEGIES = {
    "reasoning": "replication/configs/replicate_reasoning.yaml",
    "greedy": "replication/configs/replicate_greedy.yaml",
    "random": "replication/configs/replicate_random.yaml",
    "direct": "replication/configs/replicate_direct.yaml",
    "nohist": "replication/configs/replicate_nohist.yaml",
}

def run_strategy(strategy_name: str, config_path: str, model_name: str, api_base: str, api_key: str, execl_url: str):
    print(f"\n{'='*70}")
    print(f"STARTING REPLICATION EXPERIMENT: {strategy_name.upper()}")
    print(f"Config: {config_path}")
    print(f"Model: {model_name} | API Base: {api_base}")
    print(f"ExecEval URL: {execl_url}")
    print(f"{'='*70}\n")

    env = os.environ.copy()
    env["API_KEY"] = api_key
    env["API_BASE"] = api_base
    env["MODEL_NAME"] = model_name
    env["EXECL_URL"] = execl_url
    env["PYTHONPATH"] = LANTERN_DIR + ":" + env.get("PYTHONPATH", "")

    python_bin = sys.executable
    cmd = [python_bin, os.path.join(LANTERN_DIR, "main.py"), "--config", config_path]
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
    parser.add_argument("--model", default="qwen2.5-coder:1.5b", help="Model name (Ollama local model or other free model)")
    parser.add_argument("--api_base", default="http://localhost:11434/v1", help="OpenAI-compatible API base URL")
    parser.add_argument("--api_key", default="ollama", help="API key")
    parser.add_argument("--execl_url", default="http://localhost:5005", help="ExecEval URL")
    args = parser.parse_args()

    targets = list(STRATEGIES.keys()) if args.strategy == "all" else [args.strategy]
    for strat in targets:
        run_strategy(strat, STRATEGIES[strat], args.model, args.api_base, args.api_key, args.execl_url)

if __name__ == "__main__":
    main()
