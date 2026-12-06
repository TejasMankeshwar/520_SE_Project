"""
evaluate_metrics.py
Computes and summarizes all replication and extension metrics matching the
ICSE 2026 LANTERN paper and CS 520 project proposal:
- Pass@1 / Pass@10 (Repair Performance)
- MAP@k (Mean Average Precision at k)
- NDCG@k (Normalized Discounted Cumulative Gain at k)
- Precision@k, Recall@k, F1@k
- First Successful Repair Iteration (average across fixed bugs)
- Number of Translation Attempts
- LLM Usage / Cost (API calls, prompt/completion/total tokens)
"""

import os
import re
import json
import argparse
import jsonlines
import numpy as np
import pandas as pd
from collections import defaultdict


def calculate_ap_at_k(relevance_list, k):
    """Average Precision at k for a single bug's iteration relevance list."""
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
    rel = np.array(relevance_list[:k], dtype=float)
    if len(rel) == 0:
        return 0.0
    gains = 2.0 ** rel - 1.0
    discounts = np.log2(np.arange(len(rel)) + 2.0)
    return float(np.sum(gains / discounts))


def calculate_ndcg_at_k(relevance_list, k):
    rel = relevance_list[:k]
    dcg = calculate_dcg_at_k(rel, k)
    ideal_rel = sorted(relevance_list, reverse=True)[:k]
    idcg = calculate_dcg_at_k(ideal_rel, k)
    if idcg == 0.0:
        return 0.0
    return float(dcg / idcg)


def calculate_precision_at_k(relevance_list, k):
    if k <= 0:
        return 0.0
    rel = relevance_list[:k]
    return float(sum(rel)) / float(k)


def calculate_recall_at_k(relevance_list, k):
    total_rel = sum(relevance_list)
    if total_rel == 0:
        return 0.0
    return float(sum(relevance_list[:k])) / float(total_rel)


def calculate_f1_at_k(precision, recall):
    if precision + recall == 0.0:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


# Emitted by the execution harness when a patch could not be run at all (no
# language handler, or the toolchain is missing on this machine). It is a gap in
# measurement, not a failed repair, so these bugs are left out of the ranking
# metrics instead of being scored as misses. See replication/EVAL_HARNESS_FIX.md.
UNSUPPORTED_OUTCOME = "UNSUPPORTED"


def _is_sample_unsupported(sample):
    """True if the harness could not execute this patch at all."""
    ut_results = sample.get("unit_test_results", [])
    if not ut_results:
        return False
    ut_res = ut_results[0]
    if not ut_res or not isinstance(ut_res, list):
        return False
    return all(
        isinstance(x, dict) and x.get("exec_outcome") == UNSUPPORTED_OUTCOME
        for x in ut_res
    )


def _is_sample_passed(sample):
    ut_results = sample.get("unit_test_results", [])
    if not ut_results:
        return False
    ut_res = ut_results[0]
    if not ut_res or not isinstance(ut_res, list):
        return False
    return all(isinstance(x, dict) and x.get("exec_outcome") == "PASSED" for x in ut_res)


def parse_iteration_results(base_dir):
    """
    Loads cal_results/*.json keyed by actual iteration index (0 for base run,
    N for *_iter_N_* files). When multiple files exist for the same iteration,
    the latest filename chronologically wins.
    """
    cal_dir = os.path.join(base_dir, "cal_results")
    if not os.path.exists(cal_dir):
        return {}

    results_files = sorted([f for f in os.listdir(cal_dir) if f.endswith(".json")])
    summary_by_iter = {}

    for fname in results_files:
        fpath = os.path.join(cal_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            match = re.search(r"_iter_(\d+)_", fname)
            it_idx = int(match.group(1)) if match else 0
            summary_by_iter[it_idx] = data
        except Exception as e:
            print(f"Error reading {fname}: {e}")

    return summary_by_iter


def _discover_iteration_dirs(base_dir):
    iters = []
    if not os.path.exists(base_dir):
        return iters
    for name in os.listdir(base_dir):
        m = re.fullmatch(r"iter_(\d+)", name)
        if m and os.path.isdir(os.path.join(base_dir, name)):
            iters.append(int(m.group(1)))
    return sorted(iters)


def _load_eval_outcomes(eval_dir):
    """
    Returns (outcomes, unsupported) where outcomes is {bug_code_uid: bool_passed}
    across all language .jsonl files in eval_dir, and unsupported is the set of
    bug ids the harness could not execute.

    A bug the harness never ran is deliberately absent from `outcomes` rather
    than present with False. Recording it as False would count an unmeasured bug
    as a failed repair and drag down Pass@1, MAP@k, NDCG@k, P@k, R@k and F1@k.
    """
    outcomes = {}
    unsupported = set()
    if not os.path.exists(eval_dir):
        return outcomes, unsupported
    for fname in sorted(os.listdir(eval_dir)):
        if not fname.endswith(".jsonl"):
            continue
        fpath = os.path.join(eval_dir, fname)
        try:
            with jsonlines.open(fpath) as jrp:
                for sample in jrp:
                    uid = sample.get("source_data", {}).get("bug_code_uid")
                    if not uid:
                        continue
                    if _is_sample_unsupported(sample):
                        unsupported.add(uid)
                        continue
                    passed = _is_sample_passed(sample)
                    outcomes[uid] = outcomes.get(uid, False) or passed
        except Exception:
            continue
    # A bug that was runnable in at least one file is measured, not unsupported.
    unsupported -= set(outcomes.keys())
    return outcomes, unsupported


def _collect_usage_and_translations(base_dir, iter_nums):
    """
    Counts translation attempts and aggregates LLM API calls + token usage across
    all stage JSON outputs (repair, decide, trans, back_trans).
    """
    json_dirs = [os.path.join(base_dir, "repair")]
    trans_attempts = 0
    for it in iter_nums:
        it_dir = os.path.join(base_dir, f"iter_{it}")
        trans_dir = os.path.join(it_dir, "trans")
        if os.path.exists(trans_dir):
            trans_attempts += sum(1 for f in os.listdir(trans_dir) if f.endswith(".json"))
        for sub in ("decide", "trans", "repair", "back_trans"):
            json_dirs.append(os.path.join(it_dir, sub))

    api_calls = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    usage_seen = False

    for d in json_dirs:
        if not os.path.exists(d):
            continue
        for fname in os.listdir(d):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(d, fname)
            try:
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    data = json.load(f)
                oai = data.get("oai_response") or {}
                if oai:
                    api_calls += 1
                usage = oai.get("usage")
                if isinstance(usage, dict):
                    usage_seen = True
                    prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                    completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                    total_tokens += int(usage.get("total_tokens", 0) or 0)
            except Exception:
                continue

    return {
        "trans_attempts": trans_attempts,
        "api_calls": api_calls,
        "prompt_tokens": prompt_tokens if usage_seen else None,
        "completion_tokens": completion_tokens if usage_seen else None,
        "total_tokens": total_tokens if usage_seen else None,
    }


def evaluate_strategy(strat_name, sdir, k=3):
    by_iter = parse_iteration_results(sdir)
    iter_nums = _discover_iteration_dirs(sdir)
    max_it = max(iter_nums) if iter_nums else (max(by_iter.keys()) if by_iter else 0)

    # Macro Pass@1 and Pass@10 from cal_results (matching LANTERN's get_result.py)
    macro_pass_1 = None
    macro_pass_10 = None
    langs_evaluated = 0
    if by_iter:
        last_cal_it = max(by_iter.keys())
        last_data = by_iter[last_cal_it]
        p1_vals = []
        p10_vals = []
        for v_lang in last_data.values():
            if isinstance(v_lang, dict):
                if "pass@1" in v_lang and v_lang["pass@1"] is not None and not np.isnan(v_lang["pass@1"]):
                    p1_vals.append(float(v_lang["pass@1"]))
                if "pass@10" in v_lang and v_lang["pass@10"] is not None and not np.isnan(v_lang["pass@10"]):
                    p10_vals.append(float(v_lang["pass@10"]))
        langs_evaluated = len(p1_vals)
        macro_pass_1 = float(np.mean(p1_vals)) if p1_vals else 0.0
        macro_pass_10 = float(np.mean(p10_vals)) if p10_vals else None

    # Per-bug evaluation across iter 0 and iter 1..max_it
    iter0_outcomes, iter0_unsupported = _load_eval_outcomes(
        os.path.join(sdir, "eval_apr_val_execeval"))
    _loaded = {it: _load_eval_outcomes(os.path.join(sdir, f"iter_{it}", "eval"))
               for it in iter_nums}
    iter_outcomes = {it: pair[0] for it, pair in _loaded.items()}

    # Bugs the harness could not execute anywhere. Reported so the gap is
    # visible rather than silently shrinking the denominator.
    unsupported_bugs = set(iter0_unsupported)
    for pair in _loaded.values():
        unsupported_bugs |= pair[1]
    unsupported_bugs -= set(iter0_outcomes.keys())
    for m in iter_outcomes.values():
        unsupported_bugs -= set(m.keys())

    all_bugs = sorted(set(iter0_outcomes.keys()) | {u for m in iter_outcomes.values() for u in m.keys()})
    fixed_bugs = set()
    first_fix_iters = []

    for uid in all_bugs:
        if iter0_outcomes.get(uid, False):
            fixed_bugs.add(uid)
            first_fix_iters.append(0)
            continue
        for it in iter_nums:
            if iter_outcomes.get(it, {}).get(uid, False):
                fixed_bugs.add(uid)
                first_fix_iters.append(it)
                break

    # Ranking metrics over bugs that entered translation iterations (1..max_it)
    trans_bugs = sorted({u for m in iter_outcomes.values() for u in m.keys()})
    aps, ndcgs, precs, recs, f1s = [], [], [], [], []
    for uid in trans_bugs:
        # Only score iterations where this bug was actually executed. An
        # iteration that could not run it is not a ranking miss.
        rel = [1 if iter_outcomes[it].get(uid, False) else 0
               for it in iter_nums if uid in iter_outcomes[it]]
        if not rel:
            continue
        aps.append(calculate_ap_at_k(rel, k))
        ndcgs.append(calculate_ndcg_at_k(rel, k))
        p = calculate_precision_at_k(rel, k)
        r = calculate_recall_at_k(rel, k)
        precs.append(p)
        recs.append(r)
        f1s.append(calculate_f1_at_k(p, r))

    usage = _collect_usage_and_translations(sdir, iter_nums)
    # Direct repair uses repairer iterations without translation; trans_dir stays empty
    trans_attempts = 0 if strat_name == "direct" else usage["trans_attempts"]

    avg_first_iter = float(np.mean(first_fix_iters)) if first_fix_iters else None

    return {
        "Strategy": strat_name,
        "Iters": max_it,
        "Langs": langs_evaluated,
        "Fixed": f"{len(fixed_bugs)}/{len(all_bugs)}",
        "Unsupported": len(unsupported_bugs),
        "Pass@1": macro_pass_1 if macro_pass_1 is not None else (len(fixed_bugs) / len(all_bugs) if all_bugs else 0.0),
        "Pass@10": macro_pass_10,
        f"MAP@{k}": float(np.mean(aps)) if aps else 0.0,
        f"NDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
        f"P@{k}": float(np.mean(precs)) if precs else 0.0,
        f"R@{k}": float(np.mean(recs)) if recs else 0.0,
        f"F1@{k}": float(np.mean(f1s)) if f1s else 0.0,
        "AvgFirstFixIter": avg_first_iter,
        "TransAttempts": trans_attempts,
        "LLMCalls": usage["api_calls"],
        "PromptTokens": usage["prompt_tokens"],
        "CompletionTokens": usage["completion_tokens"],
        "TotalTokens": usage["total_tokens"],
    }


def format_metrics_table(rows, k=3):
    display_rows = []
    for r in rows:
        display_rows.append({
            "Strategy": r["Strategy"],
            "Iters": r["Iters"],
            "Langs": r["Langs"],
            "Fixed": r["Fixed"],
            "Unsup": r.get("Unsupported", 0),
            "Pass@1": f"{r['Pass@1']:.4f}",
            "Pass@10": f"{r['Pass@10']:.4f}" if r["Pass@10"] is not None else "N/A(n=1)",
            f"MAP@{k}": f"{r[f'MAP@{k}']:.4f}",
            f"NDCG@{k}": f"{r[f'NDCG@{k}']:.4f}",
            f"P@{k}": f"{r[f'P@{k}']:.4f}",
            f"R@{k}": f"{r[f'R@{k}']:.4f}",
            f"F1@{k}": f"{r[f'F1@{k}']:.4f}",
            "FirstFixIt": f"{r['AvgFirstFixIter']:.2f}" if r["AvgFirstFixIter"] is not None else "-",
            "TransAtt": r["TransAttempts"],
            "Calls": r["LLMCalls"],
            "Tokens": f"{r['TotalTokens']:,}" if r["TotalTokens"] is not None else "N/A",
        })
    df = pd.DataFrame(display_rows)
    header = "=" * 110 + f"\nEXPERIMENTAL EVALUATION SUMMARY (k={k})\n" + "=" * 110
    return f"\n{header}\n{df.to_string(index=False)}\n" + "=" * 110 + "\n"


def evaluate_all(results_dir, k=3):
    strategy_dirs = {}
    if os.path.exists(os.path.join(results_dir, "cal_results")):
        strategy_dirs[os.path.basename(results_dir)] = results_dir
    elif os.path.exists(results_dir):
        for d in sorted(os.listdir(results_dir)):
            p = os.path.join(results_dir, d)
            if os.path.isdir(p) and os.path.exists(os.path.join(p, "cal_results")):
                strategy_dirs[d] = p

    rows = [evaluate_strategy(strat, sdir, k=k) for strat, sdir in sorted(strategy_dirs.items())]
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate replication metrics")
    parser.add_argument("--results_dir", default="replication/results", help="Directory containing strategy runs")
    parser.add_argument("--k", type=int, default=3, help="k for MAP@k, NDCG@k, P@k, R@k, F1@k")
    parser.add_argument("--json", action="store_true", help="Output structured JSON instead of text table")
    args = parser.parse_args()

    rows = evaluate_all(args.results_dir, k=args.k)
    if args.json:
        print(json.dumps({"k": args.k, "rows": rows}, indent=2))
    else:
        print(f"Evaluating metrics in {args.results_dir} with k={args.k}...")
        if rows:
            print(format_metrics_table(rows, k=args.k))
        else:
            print(f"No calculation results found in {args.results_dir}.")
