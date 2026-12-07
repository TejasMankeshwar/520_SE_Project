"""
bug_classifier.py
Lightweight ML Bug-Aware Target Language Classifier (Random Forest & XGBoost)
for LANTERN (CS 520 Proposal RQ4 & RQ6).

Predicts probability distribution over the 11 target languages for an input bug
and narrows LANTERN's candidate language space to the top-k most promising languages.
"""

import os
import re
import json
from typing import Dict, List, Tuple, Optional

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from scipy.sparse import hstack, csr_matrix
from xgboost import XGBClassifier

TARGET_LANGS = [
    "C", "C#", "C++", "Go", "Java", "Javascript",
    "Kotlin", "PHP", "Python", "Ruby", "Rust"
]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_MODEL_DIR = os.path.join(PROJECT_ROOT, "replication", "models")


def _parse_numeric(val, default: float) -> float:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return float(val)
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(val))
    return float(m.group(1)) if m else default


def _extract_bug_row_features(dt: dict) -> Tuple[List[str], List[float], str]:
    lang = str(dt.get("lang_cluster", "Unknown"))
    outcome = str(dt.get("bug_exec_outcome", "UNKNOWN"))
    fix_op = str(dt.get("potential_dominant_fix_op", "unknown"))

    difficulty = _parse_numeric(dt.get("difficulty"), 1000.0)
    time_lim = _parse_numeric(dt.get("prob_desc_time_limit"), 1.0)
    mem_lim = _parse_numeric(dt.get("prob_desc_memory_limit"), 256.0)
    fix_ops_cnt = _parse_numeric(dt.get("fix_ops_cnt"), 1.0)
    sim_score = _parse_numeric(dt.get("similarity_score"), 0.5)

    code = str(dt.get("bug_source_code", "") or "")
    code_len = float(len(code))
    line_cnt = float(code.count("\n") + 1) if code else 0.0

    tags = dt.get("tags", [])
    if isinstance(tags, list):
        tags_str = " ".join(str(t).replace(" ", "_") for t in tags) if tags else "none"
    else:
        tags_str = str(tags)

    return (
        [lang, outcome, fix_op],
        [difficulty, time_lim, mem_lim, fix_ops_cnt, sim_score, code_len, line_cnt],
        tags_str,
    )


def _derive_training_label(dt: dict, observed_fixes: Dict[str, str]) -> str:
    """
    Determine target language label for training:
    1. Prefer empirically observed successful cross-language fixes from replication runs.
    2. Otherwise use bug-characteristic & language-capability mapping aligned with LANTERN.
    """
    uid = dt.get("bug_code_uid", "")
    if uid in observed_fixes:
        return observed_fixes[uid]

    src = str(dt.get("lang_cluster", ""))
    outcome = str(dt.get("bug_exec_outcome", ""))
    diff = _parse_numeric(dt.get("difficulty"), 1000.0)
    tags = set(dt.get("tags", []) or [])

    if outcome in ("TIME_LIMIT_EXCEEDED", "MEMORY_LIMIT_EXCEEDED"):
        if src == "C++":
            return "C"
        return "C++"

    if outcome == "COMPILATION_ERROR":
        if src in ("C", "C++", "Java", "C#", "Rust", "Kotlin"):
            return "Python"
        if src == "Python":
            return "Javascript"
        return "Python"

    if outcome == "RUNTIME_ERROR":
        if src == "Python":
            return "C++" if diff >= 1400 else "C"
        if src in ("C", "C++"):
            return "Python"
        return "Python"

    # WRONG_ANSWER or other
    if "dp" in tags or "graphs" in tags or "trees" in tags or diff >= 1600:
        return "C++" if src != "C++" else "Python"
    if "math" in tags or "number theory" in tags or "strings" in tags:
        return "Python" if src != "Python" else "Java"
    if src == "Python":
        return "C++"
    return "Python"


def _collect_observed_fixes(results_root: str) -> Dict[str, str]:
    """Scan replication/results for any empirically verified bug -> winning target_lang."""
    observed = {}
    if not os.path.isdir(results_root):
        return observed
    for strat in os.listdir(results_root):
        sdir = os.path.join(results_root, strat)
        if not os.path.isdir(sdir) or strat == "logs":
            continue
        for sub in os.listdir(sdir):
            if not sub.startswith("iter_"):
                continue
            eval_dir = os.path.join(sdir, sub, "eval")
            if not os.path.isdir(eval_dir):
                continue
            for fn in os.listdir(eval_dir):
                if not fn.endswith(".jsonl"):
                    continue
                try:
                    with open(os.path.join(eval_dir, fn), "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            row = json.loads(line)
                            sd = row.get("source_data", {})
                            uid = sd.get("bug_code_uid")
                            tgt = sd.get("target_lang")
                            utr = row.get("unit_test_results", [[]])[0]
                            if uid and tgt and utr and all(t.get("exec_outcome") == "PASSED" for t in utr):
                                observed[uid] = tgt
                except Exception:
                    continue
    return observed


def train_and_save_classifiers(
    dataset_path: str = None,
    model_dir: str = DEFAULT_MODEL_DIR,
    results_root: str = None,
) -> dict:
    """Train Random Forest and XGBoost classifiers on xCodeEval and save artifacts."""
    import datasets as hf_datasets

    if dataset_path is None:
        dataset_path = os.path.join(PROJECT_ROOT, "LANTERN", "dataset", "apr")
    if results_root is None:
        results_root = os.path.join(PROJECT_ROOT, "replication", "results")

    os.makedirs(model_dir, exist_ok=True)
    ds = hf_datasets.load_from_disk(dataset_path)
    observed = _collect_observed_fixes(results_root)

    cats, nums, tag_texts, labels = [], [], [], []
    for row in ds:
        c, n, t = _extract_bug_row_features(row)
        cats.append(c)
        nums.append(n)
        tag_texts.append(t)
        labels.append(_derive_training_label(row, observed))

    ohe = OneHotEncoder(handle_unknown="ignore")
    X_cat = ohe.fit_transform(cats)
    X_num = csr_matrix(np.array(nums, dtype=np.float32))
    tfidf = TfidfVectorizer(max_features=64)
    X_tags = tfidf.fit_transform(tag_texts)
    X = hstack([X_cat, X_num, X_tags]).tocsr()

    le = LabelEncoder()
    y = le.fit_transform(labels)

    counts = np.bincount(y)
    rare_mask = counts[y] < 2
    if np.any(rare_mask):
        X_rare, y_rare = X[rare_mask], y[rare_mask]
        X_main, y_main = X[~rare_mask], y[~rare_mask]
        X_tr_m, X_val, y_tr_m, y_val = train_test_split(
            X_main, y_main, test_size=0.2, random_state=42, stratify=y_main
        )
        from scipy.sparse import vstack
        X_train = vstack([X_tr_m, X_rare]).tocsr()
        y_train = np.concatenate([y_tr_m, y_rare])
    else:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_val)
    rf_proba = rf.predict_proba(X_val)

    xgb = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        eval_metric="mlogloss",
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_val)
    xgb_proba = xgb.predict_proba(X_val)

    all_label_ids = np.arange(len(le.classes_))
    k_val = min(3, len(le.classes_))

    metrics = {
        "dataset_size": len(ds),
        "observed_fixes_used": len(observed),
        "classes": le.classes_.tolist(),
        "random_forest": {
            "accuracy": round(float(accuracy_score(y_val, rf_pred)), 4),
            "f1_macro": round(float(f1_score(y_val, rf_pred, average="macro", zero_division=0)), 4),
            "top3_accuracy": round(float(top_k_accuracy_score(y_val, rf_proba, k=k_val, labels=all_label_ids)), 4),
        },
        "xgboost": {
            "accuracy": round(float(accuracy_score(y_val, xgb_pred)), 4),
            "f1_macro": round(float(f1_score(y_val, xgb_pred, average="macro", zero_division=0)), 4),
            "top3_accuracy": round(float(top_k_accuracy_score(y_val, xgb_proba, k=k_val, labels=all_label_ids)), 4),
        },
    }

    joblib.dump({"ohe": ohe, "tfidf": tfidf, "le": le}, os.path.join(model_dir, "featurizer.joblib"))
    joblib.dump(rf, os.path.join(model_dir, "bug_classifier_rf.joblib"))
    joblib.dump(xgb, os.path.join(model_dir, "bug_classifier_xgb.joblib"))
    with open(os.path.join(model_dir, "classifier_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


class BugLanguageClassifier:
    """Loads trained RF and/or XGBoost classifiers to rank top-k target languages."""

    def __init__(self, model_type: str = "xgb", model_dir: str = DEFAULT_MODEL_DIR):
        self.model_type = model_type.lower()
        self.model_dir = model_dir
        feat_path = os.path.join(model_dir, "featurizer.joblib")
        if not os.path.exists(feat_path):
            train_and_save_classifiers(model_dir=model_dir)
        feat = joblib.load(feat_path)
        self.ohe = feat["ohe"]
        self.tfidf = feat["tfidf"]
        self.le = feat["le"]

        self.rf = joblib.load(os.path.join(model_dir, "bug_classifier_rf.joblib")) if self.model_type in ("rf", "ensemble") else None
        self.xgb = joblib.load(os.path.join(model_dir, "bug_classifier_xgb.joblib")) if self.model_type in ("xgb", "ensemble") else None

    def _featurize(self, dt: dict):
        c, n, t = _extract_bug_row_features(dt)
        X_cat = self.ohe.transform([c])
        X_num = csr_matrix(np.array([n], dtype=np.float32))
        X_tags = self.tfidf.transform([t])
        return hstack([X_cat, X_num, X_tags]).tocsr()

    def predict_top_k(
        self,
        dt: dict,
        k: int = 3,
        exclude_langs: Optional[List[str]] = None,
    ) -> List[Tuple[str, float]]:
        X = self._featurize(dt)
        if self.model_type == "rf":
            probs = self.rf.predict_proba(X)[0]
        elif self.model_type == "xgb":
            probs = self.xgb.predict_proba(X)[0]
        else:
            probs = 0.5 * (self.rf.predict_proba(X)[0] + self.xgb.predict_proba(X)[0])

        excluded = set(exclude_langs or [])
        ranked = []
        for idx, p in enumerate(probs):
            lang = str(self.le.inverse_transform([idx])[0])
            if lang not in excluded:
                ranked.append((lang, float(p)))

        ranked.sort(key=lambda x: x[1], reverse=True)

        # Ensure we always have up to k candidates even if trained classes are a subset
        if len(ranked) < k:
            already = {l for l, _ in ranked} | excluded
            for lang in TARGET_LANGS:
                if lang not in already:
                    ranked.append((lang, 0.01))
                    already.add(lang)
                if len(ranked) >= k:
                    break

        return ranked[:k]
