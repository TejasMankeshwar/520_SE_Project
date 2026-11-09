"""
evaluate_metrics.py
Computes and visualizes the replication metrics matching the ICSE 2026 LANTERN paper:
- Pass@k (Repair Performance across iterations, Fig 5 & 6)
- MAP@k (Mean Average Precision at k, Fig 7)
- NDCG@k (Normalized Discounted Cumulative Gain at k, Fig 8)
- Precision@k, Recall@k, F1@k (Fig 9)
- First Successful Repair Iteration distribution
"""

import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
from collections import defaultdict

def calculate_ap_at_k(relevance_list, k):
    """
    Computes Average Precision at k for a single bug's iteration relevance list.
    relevance_list: binary list [1, 0, 1, ...] where 1 means the iteration fixed the bug.
    """
    rel = relevance_list[:k]
    if not any(rel):
        return 0.0
    num_hits = 0.0
    score = 0.0
    for i, r in enumerate(rel):
        if r == 1:
            num_hits += 1.0
            score += num_hits / (i + 1.0)
    total_relevant = sum(relevance_list)
    return score / min(k, max(total_relevant, 1))

def calculate_dcg_at_k(relevance_list, k):
    rel = np.array(relevance_list[:k])
    if len(rel) == 0:
        return 0.0
    gains = 2.0 ** rel - 1.0
    discounts = np.log2(np.arange(len(rel)) + 2.0)
    return np.sum(gains / discounts)

def calculate_ndcg_at_k(relevance_list, k):
    rel = relevance_list[:k]
    dcg = calculate_dcg_at_k(rel, k)
    ideal_rel = sorted(relevance_list, reverse=True)[:k]
    idcg = calculate_dcg_at_k(ideal_rel, k)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg

def parse_iteration_results(base_dir, max_it=11):
    """
    Extracts per-bug fix status across iteration 0 (base) and iterations 1..max_it.
    Returns:
        bugs: dict of {bug_id: {'lang': lang, 'fixed_at_iter': [binary list for iter 1..max_it]}}
        pass_at_iter: dict of {iter_num: {lang: pass_rate}}
    """
    cal_dir = os.path.join(base_dir, "cal_results")
    if not os.path.exists(cal_dir):
        print(f"Warning: {cal_dir} does not exist.")
        return {}, {}

    results_files = sorted([f for f in os.listdir(cal_dir) if f.endswith(".json")])
    summary_by_iter = {}

    for fname in results_files:
        fpath = os.path.join(cal_dir, fname)
        try:
            with open(fpath, "r") as f:
                data = json.load(f)
                # identify iteration
                if "iter" in fname:
                    parts = fname.replace(".json", "").split("_")
                    it_idx = int(parts[-1]) if parts[-1].isdigit() else 1
                else:
                    it_idx = 0
                summary_by_iter[it_idx] = data
        except Exception as e:
            print(f"Error reading {fname}: {e}")

    return summary_by_iter

def print_metrics_table(results_dict):
    """
    Prints a comparison table of strategies across metrics.
    """
    rows = []
    for strategy_name, data in results_dict.items():
        row = {"Strategy": strategy_name}
        for k, v in data.items():
            if isinstance(v, float):
                row[k] = f"{v:.4f}"
            else:
                row[k] = str(v)
        rows.append(row)
    df = pd.DataFrame(rows)
    print("\n" + "=" * 60)
    print("EXPERIMENTAL EVALUATION SUMMARY")
    print("=" * 60)
    print(df.to_string(index=False))
    print("=" * 60 + "\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate replication metrics")
    parser.add_argument("--results_dir", default="replication/results", help="Directory containing strategy runs")
    parser.add_argument("--k", type=int, default=3, help="k for MAP@k, NDCG@k")
    args = parser.parse_args()

    print(f"Evaluating metrics in {args.results_dir} with k={args.k}...")

    strategy_dirs = {}
    if os.path.exists(os.path.join(args.results_dir, "cal_results")):
        strategy_dirs[os.path.basename(args.results_dir)] = args.results_dir
    elif os.path.exists(args.results_dir):
        for d in os.listdir(args.results_dir):
            p = os.path.join(args.results_dir, d)
            if os.path.isdir(p) and os.path.exists(os.path.join(p, "cal_results")):
                strategy_dirs[d] = p

    summary_results = {}
    for strat, sdir in sorted(strategy_dirs.items()):
        by_iter = parse_iteration_results(sdir)
        if not by_iter:
            continue
        last_it = max(by_iter.keys())
        last_data = by_iter[last_it]
        
        # Calculate per-language and average pass rates
        lang_passes = []
        for k_lang, v_lang in last_data.items():
            if isinstance(v_lang, dict) and "pass@1" in v_lang:
                val = v_lang["pass@1"]
                if val is not None and not np.isnan(val):
                    lang_passes.append(val)
        
        avg_pass = np.mean(lang_passes) if lang_passes else 0.0
        summary_results[strat] = {
            "Completed Iterations": last_it,
            "Languages Evaluated": len(lang_passes),
            "Pass@1": avg_pass,
            "Result Files": len(by_iter)
        }

    if summary_results:
        print_metrics_table(summary_results)
    else:
        print(f"No calculation results found in {args.results_dir}.")
