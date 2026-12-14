"""
generate_report_artifacts.py
Reproducibly computes all quantitative metrics, paired statistical significance
tests (exact McNemar's test, paired Wilcoxon signed-rank test, and matched-pairs
rank-biserial correlation), and publication-quality figures for the CS 520
Final Report from the raw execution traces in replication/results/.
"""

import json
import os
import sys
from collections import Counter
import numpy as np
from scipy import stats

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from replication.scripts.web_dashboard import list_bugs_for_strategy, get_bug_trace
from replication.scripts.evaluate_metrics import calculate_ap_at_k, calculate_ndcg_at_k

RESULTS_DIR = os.path.join(PROJECT_ROOT, "replication", "results")
MODELS_DIR = os.path.join(PROJECT_ROOT, "replication", "models")
REPORT_DIR = os.path.join(PROJECT_ROOT, "report")
FIGURES_DIR = os.path.join(REPORT_DIR, "figures")

GROUP_A_LANGS = {"C", "C++", "Java", "Javascript", "Python", "Ruby"}
GROUP_B_LANGS = {"C#", "Go", "Kotlin", "PHP", "Rust"}

SINGLE_STRATEGIES = [
    "direct",
    "greedy",
    "nohist",
    "random",
    "short_3",
    "prompt_few_shot_direct",
    "prompt_decomposition_greedy",
    "prompt_combined_reasoning",
    "clf_ensemble_prompt_combined_reasoning",
]

UNIFIED_25_SPECS = [
    ("reasoning", "reasoning", "five_langs_reasoning"),
    ("prompt_cot_reasoning", "prompt_cot_reasoning", "five_langs_cot_reasoning"),
    ("clf_rf_prompt_cot_reasoning", "clf_rf_prompt_cot_reasoning", "five_langs_clf_rf_cot_reasoning"),
    ("clf_xgb_prompt_cot_reasoning", "clf_xgb_prompt_cot_reasoning", "five_langs_clf_xgb_cot_reasoning"),
]


def cliffs_delta(x, y):
    """Compute non-parametric Cliff's delta effect size (x vs y)."""
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return 0.0
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / float(nx * ny)


def ir_metrics_for_vector(vec, k=3):
    """Compute AP@k, NDCG@k, Precision@k, Recall@k, F1@k for one relevance vector."""
    ap = calculate_ap_at_k(vec, k)
    ndcg = calculate_ndcg_at_k(vec, k)
    topk = vec[:k]
    p = sum(topk) / float(k)
    tot = sum(vec)
    r = (sum(topk) / float(tot)) if tot > 0 else 0.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return ap, ndcg, p, r, f1


def _sum_tokens_for_uids(strat_dir, target_uids=None):
    """Sum prompt, completion, and total tokens across JSON stage files."""
    p_tok, c_tok, t_tok, calls = 0, 0, 0, 0
    for root, _, files in os.walk(strat_dir):
        if "cal_results" in root:
            continue
        for fn in files:
            if not fn.endswith(".json"):
                continue
            uid_guess = fn.replace(".json", "").split("_")[0]
            fp = os.path.join(root, fn)
            try:
                with open(fp, "r", encoding="utf-8") as f:
                    d = json.load(f)
                if not isinstance(d, dict):
                    continue
                if target_uids is not None:
                    sd_uid = d.get("source_data", {}).get("bug_code_uid") or uid_guess
                    if sd_uid not in target_uids:
                        continue
                u = d.get("oai_response", {}).get("usage") or d.get("usage")
                if isinstance(u, dict):
                    p_tok += u.get("prompt_tokens", 0) or 0
                    c_tok += u.get("completion_tokens", 0) or 0
                    t_tok += u.get("total_tokens", 0) or 0
                    calls += 1
            except Exception:
                pass
    return p_tok, c_tok, t_tok, calls


def _aggregate_bug_pairs(name, bug_pairs, token_pairs):
    """Compute standardized metrics from a list of (strategy_dir_name, bug_dict) pairs."""
    n = len(bug_pairs)
    fixed = [(s, b) for s, b in bug_pairs if b["fixed"]]

    ap_13, ndcg_13, f1_13 = [], [], []
    ap_02, ndcg_02, p_02, r_02, f1_02 = [], [], [], [], []
    trans_attempts = 0
    pass_vec = []
    speed_vec = []

    for s, b in bug_pairs:
        pass_vec.append(1 if b["fixed"] else 0)
        speed_vec.append((4 - b["fixed_in_iter"]) if b["fixed"] and b["fixed_in_iter"] is not None else 0)
        tr = get_bug_trace(s, b["bug_code_uid"])
        r0 = 1 if tr["initial"]["iter0_eval"].get("outcome") == "PASSED" else 0
        rels_after = []
        for it in tr["iterations"]:
            ev = it.get("stages", {}).get("re_eval", {})
            rels_after.append(1 if ev.get("outcome") == "PASSED" else 0)
            tlang = it.get("target_lang")
            if tlang and tlang != b["lang"] and tlang != "Same Language":
                trans_attempts += 1

        vec_13 = (rels_after + [0, 0, 0])[:3]
        vec_02 = ([r0] + rels_after + [0, 0, 0])[:3]

        ap, nd, _, _, f1 = ir_metrics_for_vector(vec_13, k=3)
        ap_13.append(ap)
        ndcg_13.append(nd)
        f1_13.append(f1)

        ap2, nd2, p2, r2, f12 = ir_metrics_for_vector(vec_02, k=3)
        ap_02.append(ap2)
        ndcg_02.append(nd2)
        p_02.append(p2)
        r_02.append(r2)
        f1_02.append(f12)

    p_tok, c_tok, t_tok, calls = 0, 0, 0, 0
    for sdir, uids in token_pairs:
        dp, dc, dt, dn = _sum_tokens_for_uids(os.path.join(RESULTS_DIR, sdir), uids)
        p_tok += dp
        c_tok += dc
        t_tok += dt
        calls += dn

    avg_iter = float(np.mean([b["fixed_in_iter"] for _, b in fixed])) if fixed else None
    fixed_details = [
        {
            "bug_uid": b["bug_code_uid"],
            "lang": b["lang"],
            "fixed_in_iter": b["fixed_in_iter"],
            "route_chain": b["route_chain"],
        }
        for _, b in fixed
    ]

    return {
        "strategy": name,
        "n": n,
        "fixed": len(fixed),
        "pass_at_1": (len(fixed) / float(n)) if n else 0.0,
        "map_at_3_iter1_3": float(np.mean(ap_13)) if ap_13 else 0.0,
        "ndcg_at_3_iter1_3": float(np.mean(ndcg_13)) if ndcg_13 else 0.0,
        "f1_at_3_iter1_3": float(np.mean(f1_13)) if f1_13 else 0.0,
        "map_at_3_iter0_2": float(np.mean(ap_02)) if ap_02 else 0.0,
        "ndcg_at_3_iter0_2": float(np.mean(ndcg_02)) if ndcg_02 else 0.0,
        "p_at_3_iter0_2": float(np.mean(p_02)) if p_02 else 0.0,
        "r_at_3_iter0_2": float(np.mean(r_02)) if r_02 else 0.0,
        "f1_at_3_iter0_2": float(np.mean(f1_02)) if f1_02 else 0.0,
        "avg_fix_iter": avg_iter,
        "trans_attempts": trans_attempts,
        "api_calls": calls,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": t_tok,
        "fixed_details": fixed_details,
        "uid_outcomes": {
            b["bug_code_uid"]: (
                1 if b["fixed"] else 0,
                (4 - b["fixed_in_iter"]) if b["fixed"] and b["fixed_in_iter"] is not None else 0,
            )
            for _, b in bug_pairs
        },
        "pass_vec": pass_vec,
        "speed_vec": speed_vec,
        "lang_counts": dict(sorted(Counter(b["lang"] for _, b in bug_pairs).items())),
        "fixed_lang_counts": dict(sorted(Counter(b["lang"] for _, b in fixed).items())),
    }


def collect_all_metrics():
    """Collect single-run metrics and unified 25-bug 11-language metrics."""
    metrics = {}
    for s in SINGLE_STRATEGIES:
        bugs = list_bugs_for_strategy(s)
        pairs = [(s, b) for b in bugs]
        metrics[s] = _aggregate_bug_pairs(s, pairs, [(s, None)])

    for out_name, dir_a, dir_b in UNIFIED_25_SPECS:
        ba = [b for b in list_bugs_for_strategy(dir_a) if b["lang"] in GROUP_A_LANGS]
        bb = [b for b in list_bugs_for_strategy(dir_b) if b["lang"] in GROUP_B_LANGS]
        pairs = [(dir_a, b) for b in ba] + [(dir_b, b) for b in bb]
        uids_a = {b["bug_code_uid"] for b in ba}
        uids_b = {b["bug_code_uid"] for b in bb}
        metrics[out_name] = _aggregate_bug_pairs(out_name, pairs, [(dir_a, uids_a), (dir_b, uids_b)])
    return metrics


def setup_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })


def generate_figures(metrics_map, clf_metrics):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    setup_style()

    # Figure 1: Unified Pass@1 & Convergence Latency across apr_subset_22 strategies
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0]})

    order_22 = [
        ("direct", "Direct\n(n=17)", "#7f8c8d"),
        ("greedy", "Greedy\n(n=17)", "#5dade2"),
        ("nohist", "NoHist\n(n=17)", "#48c9b0"),
        ("random", "Random\n(n=17)", "#2e86c1"),
        ("reasoning", "Reasoning\n(n=25)", "#1f618d"),
        ("prompt_cot_reasoning", "CoT+Reas.\n(n=25)", "#f39c12"),
        ("clf_rf_prompt_cot_reasoning", "RF+CoT\n(n=25)", "#27ae60"),
        ("clf_xgb_prompt_cot_reasoning", "XGB+CoT\n(n=25)", "#1e8449"),
    ]
    labels = [x[1] for x in order_22]
    vals = [metrics_map[x[0]]["pass_at_1"] * 100.0 for x in order_22]
    cols = [x[2] for x in order_22]

    x = np.arange(len(labels))
    bars = ax1.bar(x, vals, width=0.58, color=cols, edgecolor="black", linewidth=0.6)
    for rect in bars:
        h = rect.get_height()
        ax1.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=8.2, fontweight="bold")

    ax1.axvline(4.5, color="#c0392b", linestyle=":", linewidth=1.3)
    ax1.text(2.0, 35.5, "Base Replication", ha="center", fontsize=9, fontweight="bold", color="#2c3e50")
    ax1.text(6.0, 35.5, "Extensions", ha="center", fontsize=9, fontweight="bold", color="#1e8449")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylim(0, 39.5)
    ax1.set_ylabel("Pass@1 Repair Rate (%)")
    ax1.set_title("(a) Replicated & Extended Pass@1 Across All 11 Languages")

    batch_b = ["reasoning", "prompt_cot_reasoning", "clf_rf_prompt_cot_reasoning", "clf_xgb_prompt_cot_reasoning"]
    b_labels = ["Base\nReasoning", "CoT +\nReasoning", "RF + CoT\nReasoning", "XGB + CoT\nReasoning"]
    avg_iters = [metrics_map[s]["avg_fix_iter"] for s in batch_b]
    colors_b = ["#1f618d", "#f39c12", "#27ae60", "#1e8449"]

    bars_it = ax2.bar(np.arange(len(b_labels)), avg_iters, width=0.52, color=colors_b, edgecolor="black", linewidth=0.6)
    for rect in bars_it:
        h = rect.get_height()
        ax2.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(b_labels)))
    ax2.set_xticklabels(b_labels, fontsize=8.5)
    ax2.set_ylim(0, 1.25)
    ax2.set_ylabel("Mean First-Fix Iteration (Lower = Faster)")
    ax2.set_title("(b) Convergence Latency on Solved Bugs (n=25)")

    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_apr22_pass_and_convergence.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, "fig1_apr22_pass_and_convergence.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Ranking Quality (MAP@3, NDCG@3, F1@3 over Iter 0..2) & Token Consumption
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    rank_strats = [
        ("direct", "Direct"),
        ("greedy", "Greedy"),
        ("nohist", "NoHist"),
        ("random", "Random"),
        ("reasoning", "Reasoning"),
        ("prompt_cot_reasoning", "CoT"),
        ("clf_rf_prompt_cot_reasoning", "RF+CoT"),
        ("clf_xgb_prompt_cot_reasoning", "XGB+CoT"),
    ]
    rx = np.arange(len(rank_strats))
    rw = 0.26
    maps = [metrics_map[s[0]]["map_at_3_iter0_2"] for s in rank_strats]
    ndcgs = [metrics_map[s[0]]["ndcg_at_3_iter0_2"] for s in rank_strats]
    f1s = [metrics_map[s[0]]["f1_at_3_iter0_2"] for s in rank_strats]

    ax1.bar(rx - rw, maps, rw, label="MAP@3 (Iter 0-2)", color="#2980b9", edgecolor="black", linewidth=0.4)
    ax1.bar(rx, ndcgs, rw, label="NDCG@3 (Iter 0-2)", color="#8e44ad", edgecolor="black", linewidth=0.4)
    ax1.bar(rx + rw, f1s, rw, label="F1@3 (Iter 0-2)", color="#16a085", edgecolor="black", linewidth=0.4)
    ax1.set_xticks(rx)
    ax1.set_xticklabels([s[1] for s in rank_strats], rotation=20, ha="right")
    ax1.set_ylim(0, 0.34)
    ax1.set_ylabel("Ranking Score (0.0 - 1.0)")
    ax1.set_title("(a) Early-Fix Ranking Metrics across Iterations 0-2")
    ax1.legend(loc="upper left", frameon=True)

    tok_strats = [
        ("prompt_cot_reasoning", "CoT + Reasoning\n(289 LLM calls)", "#f39c12"),
        ("clf_rf_prompt_cot_reasoning", "RF + CoT\n(-15.3% tokens)", "#27ae60"),
        ("clf_xgb_prompt_cot_reasoning", "XGB + CoT\n(-16.5% tokens)", "#1e8449"),
    ]
    tx = np.arange(len(tok_strats))
    p_toks = [metrics_map[s[0]]["prompt_tokens"] / 1000.0 for s in tok_strats]
    c_toks = [metrics_map[s[0]]["completion_tokens"] / 1000.0 for s in tok_strats]
    ax2.bar(tx, p_toks, 0.45, label="Prompt Tokens (K)", color="#5d6d7e", edgecolor="black", linewidth=0.5)
    ax2.bar(tx, c_toks, 0.45, bottom=p_toks, label="Completion Tokens (K)", color="#eb984e", edgecolor="black", linewidth=0.5)
    for i in range(len(tx)):
        tot_k = p_toks[i] + c_toks[i]
        ax2.annotate(f"{tot_k:.1f}K", xy=(tx[i], tot_k), xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(tx)
    ax2.set_xticklabels([s[1] for s in tok_strats])
    ax2.set_ylim(0, 325)
    ax2.set_ylabel("Total LLM Tokens (Thousands)")
    ax2.set_title("(b) Token Overhead on Identical 25-Bug Run")
    ax2.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig2_ranking_and_tokens.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, "fig2_ranking_and_tokens.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Classifier Surrogate Policy Validation (N_test=1,014 of 5,068) & apr_subset_3 Ablation
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))

    c_names = ["Policy Acc.", "Macro-F1", "Top-3 Agr."]
    rf_vals = [clf_metrics["random_forest"]["accuracy"] * 100.0,
               clf_metrics["random_forest"]["f1_macro"] * 100.0,
               clf_metrics["random_forest"]["top3_accuracy"] * 100.0]
    xgb_vals = [clf_metrics["xgboost"]["accuracy"] * 100.0,
                clf_metrics["xgboost"]["f1_macro"] * 100.0,
                clf_metrics["xgboost"]["top3_accuracy"] * 100.0]
    cx = np.arange(len(c_names))
    cw = 0.34
    r1 = ax1.bar(cx - cw / 2, rf_vals, cw, label="Random Forest (200 trees)", color="#2ecc71", edgecolor="black", linewidth=0.5)
    r2 = ax1.bar(cx + cw / 2, xgb_vals, cw, label="XGBoost (200 trees)", color="#1b4f72", edgecolor="black", linewidth=0.5)
    for rect in r1:
        h = rect.get_height()
        ax1.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    for rect in r2:
        h = rect.get_height()
        ax1.annotate(f"{h:.2f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(cx)
    ax1.set_xticklabels(c_names)
    ax1.set_ylim(85, 103.5)
    ax1.set_ylabel("Held-out 20% Test Agreement (%)")
    ax1.set_title("(a) Surrogate Policy Fidelity (N_test=1,014 of 5,068)")
    ax1.legend(loc="lower right", frameon=True)

    s3_list = [
        ("short_3", "Base\n(short_3)"),
        ("prompt_few_shot_direct", "Few-Shot\nDirect"),
        ("prompt_decomposition_greedy", "Decomp.\nGreedy"),
        ("prompt_combined_reasoning", "Combined\nReasoning"),
        ("clf_ensemble_prompt_combined_reasoning", "Ensemble +\nCombined"),
    ]
    sx = np.arange(len(s3_list))
    sw = 0.28
    s3_pass = [metrics_map[s[0]]["pass_at_1"] * 100.0 for s in s3_list]
    s3_map = [metrics_map[s[0]]["map_at_3_iter0_2"] * 100.0 for s in s3_list]
    s3_ndcg = [metrics_map[s[0]]["ndcg_at_3_iter0_2"] * 100.0 for s in s3_list]

    ax2.bar(sx - sw, s3_pass, sw, label="Pass@1 (%)", color="#2e86c1", edgecolor="black", linewidth=0.5)
    ax2.bar(sx, s3_map, sw, label="MAP@3 x100", color="#f39c12", edgecolor="black", linewidth=0.5)
    ax2.bar(sx + sw, s3_ndcg, sw, label="NDCG@3 x100", color="#27ae60", edgecolor="black", linewidth=0.5)
    for i in range(len(sx)):
        ax2.annotate(f"{s3_pass[i]:.1f}%", xy=(sx[i] - sw, s3_pass[i]), xytext=(-2, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b4f72")
        ax2.annotate(f"{s3_map[i]:.1f}", xy=(sx[i], s3_map[i]), xytext=(2, 3 if abs(s3_map[i] - s3_pass[i]) > 4 else 11),
                     textcoords="offset points", ha="center", va="bottom", fontsize=7.3, color="#b9770e")
    ax2.set_xticks(sx)
    ax2.set_xticklabels([s[1] for s in s3_list], fontsize=8.5)
    ax2.set_ylim(0, 92)
    ax2.set_ylabel("Percentage / Scaled Score (0-100)")
    ax2.set_title("(b) Controlled Subset Ablation (apr_subset_3)")
    ax2.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.2)

    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig3_classifier_and_subset3.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, "fig3_classifier_and_subset3.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Unified 11-Language Per-Language Repair Matrix (n=25)
    langs = ["C", "C#", "C++", "Go", "Java", "Javascript", "Kotlin", "PHP", "Python", "Ruby", "Rust"]
    strats_hm = [
        ("reasoning", "Base Reasoning (n=25)"),
        ("prompt_cot_reasoning", "CoT + Reasoning (n=25)"),
        ("clf_rf_prompt_cot_reasoning", "RF + CoT (n=25)"),
        ("clf_xgb_prompt_cot_reasoning", "XGB + CoT (n=25)"),
    ]
    mat = np.zeros((len(strats_hm), len(langs)))
    annots = []
    for i, (sname, _) in enumerate(strats_hm):
        lc = metrics_map[sname]["lang_counts"]
        fc = metrics_map[sname]["fixed_lang_counts"]
        row_ann = []
        for j, lang in enumerate(langs):
            tot = lc.get(lang, 0)
            fix = fc.get(lang, 0)
            rate = (fix / float(tot) * 100.0) if tot > 0 else 0.0
            mat[i, j] = rate
            row_ann.append(f"{fix}/{tot}")
        annots.append(row_ann)

    fig, ax = plt.subplots(figsize=(11.5, 3.4))
    im = ax.imshow(mat, cmap="YlGn", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(langs)))
    ax.set_xticklabels(["JS" if l == "Javascript" else l for l in langs], fontsize=9)
    ax.set_yticks(np.arange(len(strats_hm)))
    ax.set_yticklabels([s[1] for s in strats_hm], fontsize=9)
    for i in range(len(strats_hm)):
        for j in range(len(langs)):
            val = mat[i, j]
            txt_col = "white" if val > 60 else "black"
            ax.text(j, i, annots[i][j], ha="center", va="center", color=txt_col, fontsize=9,
                    fontweight="bold" if val > 0 else "normal")
    ax.set_title("Per-Language Repair Outcomes Across All 11 xCodeEval Languages (n=25)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("Language Fix Rate (%)")
    plt.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "fig4_language_heatmap.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(FIGURES_DIR, "fig4_language_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    with open(os.path.join(MODELS_DIR, "classifier_metrics.json"), "r", encoding="utf-8") as f:
        clf_metrics = json.load(f)

    metrics_map = collect_all_metrics()
    print("=" * 110)
    print("UNIFIED EXPERIMENTAL METRICS SUMMARY")
    print("=" * 110)
    order = [
        "direct", "greedy", "nohist", "random",
        "reasoning", "prompt_cot_reasoning", "clf_rf_prompt_cot_reasoning", "clf_xgb_prompt_cot_reasoning",
        "short_3", "prompt_few_shot_direct", "prompt_decomposition_greedy",
        "prompt_combined_reasoning", "clf_ensemble_prompt_combined_reasoning",
    ]
    for s in order:
        m = metrics_map[s]
        avg_it_str = f"{m['avg_fix_iter']:.2f}" if m["avg_fix_iter"] is not None else "N/A"
        print(
            f"{s:38s} | n={m['n']:2d} fix={m['fixed']} "
            f"Pass@1={m['pass_at_1']*100:5.2f}% | "
            f"MAP@3(0-2)={m['map_at_3_iter0_2']:.4f} NDCG@3(0-2)={m['ndcg_at_3_iter0_2']:.4f} F1@3={m['f1_at_3_iter0_2']:.4f} | "
            f"MAP@3(1-3)={m['map_at_3_iter1_3']:.4f} | avgIt={avg_it_str} | trans={m['trans_attempts']:2d} totTok={m['total_tokens']}"
        )

    stat_tests = {}
    pairs = [
        ("random_vs_direct", "random", "direct"),
        ("rf_cot_vs_cot", "clf_rf_prompt_cot_reasoning", "prompt_cot_reasoning"),
        ("xgb_cot_vs_cot", "clf_xgb_prompt_cot_reasoning", "prompt_cot_reasoning"),
        ("xgb_cot_vs_reasoning", "clf_xgb_prompt_cot_reasoning", "reasoning"),
        ("ensemble_vs_short3", "clf_ensemble_prompt_combined_reasoning", "short_3"),
    ]
    print("\n" + "=" * 110)
    print("PAIRED STATISTICAL TESTS ON MATCHED BUG UIDS (MCNEMAR & WILCOXON SIGNED-RANK)")
    print("=" * 110)
    for label, s_b, s_a in pairs:
        ub = metrics_map[s_b]["uid_outcomes"]
        ua = metrics_map[s_a]["uid_outcomes"]
        common_uids = sorted(set(ub) & set(ua))
        assert len(common_uids) == len(ub) == len(ua), f"UID mismatch for {label}"

        b_only = sum(1 for u in common_uids if ub[u][0] == 1 and ua[u][0] == 0)
        a_only = sum(1 for u in common_uids if ub[u][0] == 0 and ua[u][0] == 1)
        both_fix = sum(1 for u in common_uids if ub[u][0] == 1 and ua[u][0] == 1)
        both_fail = sum(1 for u in common_uids if ub[u][0] == 0 and ua[u][0] == 0)
        if (b_only + a_only) > 0:
            p_mcnemar = float(stats.binomtest(min(b_only, a_only), b_only + a_only, 0.5, alternative="two-sided").pvalue)
        else:
            p_mcnemar = 1.0

        spd_diffs = np.array([ub[u][1] - ua[u][1] for u in common_uids], dtype=float)
        nz_diffs = spd_diffs[spd_diffs != 0]
        if len(nz_diffs) > 0:
            w_res_2s = stats.wilcoxon(spd_diffs, alternative="two-sided")
            w_res_1s = stats.wilcoxon(spd_diffs, alternative="greater")
            ranks = stats.rankdata(np.abs(nz_diffs))
            w_plus = float(np.sum(ranks[nz_diffs > 0]))
            w_minus = float(np.sum(ranks[nz_diffs < 0]))
            r_rb = (w_plus - w_minus) / (w_plus + w_minus)
            w_stat = float(w_res_2s.statistic)
            p_wilcoxon_2s = float(w_res_2s.pvalue)
            p_wilcoxon_1s = float(w_res_1s.pvalue)
        else:
            w_stat, p_wilcoxon_2s, p_wilcoxon_1s, r_rb = 0.0, 1.0, 1.0, 0.0

        stat_tests[label] = {
            "n_paired": len(common_uids),
            "both_fixed": both_fix,
            "both_failed": both_fail,
            "b_only_fixed": b_only,
            "a_only_fixed": a_only,
            "mcnemar_p_two_sided": p_mcnemar,
            "wilcoxon_speed_W": w_stat,
            "wilcoxon_speed_nz": int(len(nz_diffs)),
            "wilcoxon_speed_p_two_sided": p_wilcoxon_2s,
            "wilcoxon_speed_p_one_sided": p_wilcoxon_1s,
            "matched_rank_biserial_r": float(r_rb),
        }
        print(
            f"{label:24s} (n={len(common_uids):2d}) | McNemar (b={b_only}, c={a_only}): p={p_mcnemar:.4f} | "
            f"Wilcoxon Speed (nz={len(nz_diffs)}): W={w_stat:4.1f}, p(2s)={p_wilcoxon_2s:.4f}, "
            f"p(1s)={p_wilcoxon_1s:.4f}, r_rb={r_rb:+.4f}"
        )

    generate_figures(metrics_map, clf_metrics)

    out_json = os.path.join(REPORT_DIR, "metrics_summary.json")
    os.makedirs(REPORT_DIR, exist_ok=True)
    clean_metrics = {
        k: {kk: vv for kk, vv in v.items() if kk not in ("pass_vec", "speed_vec", "uid_outcomes")}
        for k, v in metrics_map.items()
    }
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({
            "classifier_metrics": clf_metrics,
            "strategy_metrics": clean_metrics,
            "statistical_tests": stat_tests,
        }, f, indent=2)
    print(f"\nSaved metrics summary to {out_json} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
