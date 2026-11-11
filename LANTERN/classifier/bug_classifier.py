"""
bug_classifier.py
Lightweight Bug Characteristics Classifier for LANTERN (RQ4 Extension).

Predicts characteristics of an input bug (category, bottleneck, complexity,
algorithmic focus) and narrows the candidate language space down from 11 languages
to the top-K most relevant candidate languages. The LLM analyzer in LANTERN then
selects the final target language from these narrowed candidates.
"""

import os
import re
import json
import logging
import numpy as np

# Canonical 11 target languages supported by LANTERN and xCodeEval
ALL_TARGET_LANGUAGES = [
    "C", "C#", "C++", "Go", "Java", "Javascript", "Kotlin", "PHP", "Python", "Ruby", "Rust"
]

# Top frequent tags in xCodeEval APR benchmark
BENCHMARK_TAGS = [
    "math", "brute force", "implementation", "greedy", "dp",
    "number theory", "strings", "constructive algorithms", "sortings",
    "combinatorics", "graphs", "binary search", "geometry", "bitmasks", "games"
]

EXEC_OUTCOMES = [
    "COMPILATION_ERROR", "TIME_LIMIT_EXCEEDED", "MEMORY_LIMIT_EXCEEDED",
    "WRONG_ANSWER", "RUNTIME_ERROR"
]


class LightweightBugClassifier:
    """
    Lightweight, hybrid classifier that predicts bug characteristics and
    narrows down the candidate language space for LANTERN's LLM analyzer.
    """

    def __init__(self, model_path=None, top_k=3):
        self.top_k = top_k
        self.model_path = model_path
        self.model = None
        self.vectorizer = None
        self._load_model_if_available()

    def _load_model_if_available(self):
        """Attempt to load a pre-trained scikit-learn model artifact if present."""
        default_dir = os.path.dirname(os.path.abspath(__file__))
        candidate_paths = [
            self.model_path,
            os.path.join(default_dir, "model", "bug_classifier.joblib"),
            os.path.join(default_dir, "model", "bug_classifier.pkl")
        ]
        for p in candidate_paths:
            if p and os.path.exists(p):
                try:
                    import joblib
                    bundle = joblib.load(p)
                    if isinstance(bundle, dict):
                        self.model = bundle.get("model")
                        self.vectorizer = bundle.get("vectorizer")
                    else:
                        self.model = bundle
                    logging.info(f"Loaded pre-trained bug classifier from {p}")
                    return
                except Exception as e:
                    logging.warning(f"Could not load classifier artifact from {p}: {e}")

    @staticmethod
    def _parse_time_limit(tl_str):
        if not tl_str:
            return 1.0
        m = re.search(r"([\d\.]+)", str(tl_str))
        if m:
            return float(m.group(1))
        return 1.0

    @staticmethod
    def _parse_memory_limit(ml_str):
        if not ml_str:
            return 256.0
        m = re.search(r"([\d\.]+)", str(ml_str))
        if m:
            val = float(m.group(1))
            # If specified in gigabytes
            if "gigabyte" in str(ml_str).lower() or "gb" in str(ml_str).lower():
                val *= 1024.0
            return val
        return 256.0

    def extract_features(self, bug_dict):
        """
        Extracts tabular numerical/categorical and code-structural features
        from an input bug dictionary.
        """
        code = str(bug_dict.get("bug_source_code", ""))
        lines = code.split("\n")
        line_count = len(lines)
        code_len = len(code)
        avg_line_len = code_len / max(line_count, 1)

        # Code syntactic proxy indicators
        has_recursion = 1 if re.search(r"\b([a-zA-Z_]\w*)\s*\([^)]*\)\s*\{[^}]*\b\1\s*\(", code) else 0
        has_pointers = 1 if ("*" in code and ("malloc" in code or "free" in code or "->" in code)) else 0
        has_loops = 1 if re.search(r"\b(for|while|loop)\b", code) else 0
        has_bitwise = 1 if re.search(r"(<<|>>|&|\||\^)", code) else 0
        has_classes = 1 if re.search(r"\b(class|struct|interface)\b", code) else 0
        has_dynamic_collections = 1 if re.search(r"\b(vector|List|ArrayList|dict|map|set|Vec)\b", code) else 0

        # Problem metadata
        raw_diff = bug_dict.get("difficulty", 1000)
        try:
            difficulty = float(raw_diff) if raw_diff is not None else 1000.0
        except (ValueError, TypeError):
            difficulty = 1000.0

        time_lmt = self._parse_time_limit(bug_dict.get("prob_desc_time_limit", "1 second"))
        mem_lmt = self._parse_memory_limit(bug_dict.get("prob_desc_memory_limit", "256 megabytes"))

        # Execution outcome one-hot
        exec_outcome = str(bug_dict.get("bug_exec_outcome", "WRONG_ANSWER")).strip()
        outcome_feats = [1 if exec_outcome == oc else 0 for oc in EXEC_OUTCOMES]

        # Tags multi-hot
        raw_tags = bug_dict.get("tags", [])
        if isinstance(raw_tags, str):
            try:
                raw_tags = json.loads(raw_tags)
            except Exception:
                raw_tags = [t.strip() for t in raw_tags.split(",")]
        tag_set = set(raw_tags) if isinstance(raw_tags, (list, set)) else set()
        tag_feats = [1 if t in tag_set else 0 for t in BENCHMARK_TAGS]

        feature_vector = np.array([
            line_count,
            code_len,
            avg_line_len,
            has_recursion,
            has_pointers,
            has_loops,
            has_bitwise,
            has_classes,
            has_dynamic_collections,
            difficulty,
            time_lmt,
            mem_lmt
        ] + outcome_feats + tag_feats, dtype=float)

        return feature_vector

    def predict_characteristics(self, bug_dict):
        """
        Analyzes the bug input and predicts structured bug characteristics:
        - category: high-level fault classification
        - primary_bottleneck: underlying root issue
        - complexity_level: Low, Medium, High
        - algorithmic_focus: dominant problem categories
        - fix_pattern_affinity: estimated fix operation requirement
        """
        exec_outcome = str(bug_dict.get("bug_exec_outcome", "WRONG_ANSWER")).strip()
        raw_diff = bug_dict.get("difficulty", 1000)
        try:
            difficulty = float(raw_diff) if raw_diff is not None else 1000.0
        except (ValueError, TypeError):
            difficulty = 1000.0

        time_lmt = self._parse_time_limit(bug_dict.get("prob_desc_time_limit", "1 second"))
        mem_lmt = self._parse_memory_limit(bug_dict.get("prob_desc_memory_limit", "256 megabytes"))
        source_lang = str(bug_dict.get("lang_cluster", bug_dict.get("lang", "Unknown")))

        # Tags
        raw_tags = bug_dict.get("tags", [])
        if isinstance(raw_tags, str):
            try:
                raw_tags = json.loads(raw_tags)
            except Exception:
                raw_tags = [t.strip() for t in raw_tags.split(",")]
        tags_list = list(raw_tags) if isinstance(raw_tags, (list, set)) else []

        code = str(bug_dict.get("bug_source_code", ""))

        # 1. Categorize bug type & primary bottleneck
        if exec_outcome == "TIME_LIMIT_EXCEEDED":
            category = "Performance / Execution Timeout"
            bottleneck = "Time Complexity & Runtime Overhead (CPU-bound)"
        elif exec_outcome == "MEMORY_LIMIT_EXCEEDED":
            category = "Resource Exhaustion / Memory Limit"
            bottleneck = "Memory Footprint & Deep Recursion / Allocation (RAM-bound)"
        elif exec_outcome == "COMPILATION_ERROR":
            category = "Syntax & Type Incompatibility"
            bottleneck = "Type Strictness / Compiler Verification / Missing Declarations"
        elif exec_outcome == "RUNTIME_ERROR":
            category = "Runtime Exception / Memory Safety"
            bottleneck = "Out-of-Bounds Indexing, Null Dereference, or Segmentation Fault"
        else:
            category = "Algorithmic & Logic Error"
            bottleneck = "Wrong Output Logic, Boundary Conditions, or Math Formulation"

        # 2. Complexity level
        if difficulty < 1200:
            complexity = "Low (Simple Implementation/Direct Logic)"
        elif difficulty <= 1700:
            complexity = "Medium (Standard Algorithmic Pattern)"
        else:
            complexity = "High (Advanced Data Structures / Complex Math / Optimization)"

        # 3. Dominant fix operation
        fix_op = str(bug_dict.get("potential_dominant_fix_op", "replace")).lower()
        if fix_op not in ["replace", "insert", "delete"]:
            fix_op = "replace"

        return {
            "category": category,
            "primary_bottleneck": bottleneck,
            "complexity_level": complexity,
            "difficulty_score": difficulty,
            "time_limit": f"{time_lmt}s",
            "memory_limit": f"{mem_lmt}MB",
            "algorithmic_focus": tags_list if tags_list else ["implementation"],
            "source_language": source_lang,
            "dominant_fix_operation": fix_op
        }

    def _compute_empirical_affinity(self, characteristics, bug_dict):
        """
        Computes affinity scores across all 11 target languages based on
        empirical repair efficacy and language architectural strengths.
        """
        outcome = str(bug_dict.get("bug_exec_outcome", "WRONG_ANSWER")).strip()
        diff = characteristics["difficulty_score"]
        tags = set(t.lower() for t in characteristics["algorithmic_focus"])
        src_lang = characteristics["source_language"]

        # Base scores
        scores = {lang: 1.0 for lang in ALL_TARGET_LANGUAGES}

        # 1. Execution outcome affinities
        if outcome == "TIME_LIMIT_EXCEEDED":
            # High-performance compiled languages strongly eliminate TLE
            scores["C++"] += 3.5
            scores["Rust"] += 3.2
            scores["C"] += 2.8
            scores["Go"] += 2.2
            scores["Java"] += 1.2
            # Interpreted/slow languages heavily penalized for TLE
            scores["Python"] -= 2.0
            scores["Ruby"] -= 2.0
            scores["PHP"] -= 2.0
            scores["Javascript"] -= 1.0

        elif outcome == "MEMORY_LIMIT_EXCEEDED":
            # Low-memory footprint languages
            scores["C++"] += 3.2
            scores["Rust"] += 3.0
            scores["C"] += 3.0
            scores["Go"] += 1.8
            scores["Java"] -= 1.5
            scores["Python"] -= 1.5

        elif outcome == "COMPILATION_ERROR":
            # Strong compilers and high-resource training corpora help resolve syntax/typing
            scores["Python"] += 2.5   # simple syntax helps circumvent complex compiler issues
            scores["C++"] += 2.2
            scores["Java"] += 2.0
            scores["C#"] += 1.8
            scores["Rust"] += 1.6

        elif outcome == "RUNTIME_ERROR":
            # Memory safety and bounds checking prevent runtime segfaults
            scores["Rust"] += 2.8
            scores["Java"] += 2.4
            scores["Go"] += 2.2
            scores["Python"] += 2.0
            scores["C#"] += 1.8
            scores["C"] -= 1.5   # prone to segfaults

        else:  # WRONG_ANSWER (logic/math/algorithm)
            # High LLM capability and expressive languages
            scores["Python"] += 2.8
            scores["C++"] += 2.5
            scores["Java"] += 2.2
            scores["Rust"] += 1.8
            scores["C#"] += 1.5

        # 2. Algorithmic tags affinities
        if any(t in tags for t in ["dp", "greedy", "math", "number theory"]):
            scores["Python"] += 1.2
            scores["C++"] += 1.2
            scores["Java"] += 0.8
        if any(t in tags for t in ["graphs", "data structures", "sortings"]):
            scores["C++"] += 1.5
            scores["Java"] += 1.2
            scores["Rust"] += 1.0
        if any(t in tags for t in ["strings", "implementation"]):
            scores["Python"] += 1.5
            scores["Javascript"] += 1.0
            scores["Java"] += 0.8

        # 3. Difficulty affinity
        if diff > 1700:
            # Complex competitive problems favor C++ and Rust for fine control
            scores["C++"] += 1.5
            scores["Rust"] += 1.0
        elif diff < 1200:
            # Simple bugs favor expressive concise languages
            scores["Python"] += 1.2
            scores["Ruby"] += 0.8

        # 4. Cross-language diversification: encourage translating away from the same buggy language
        if src_lang in scores:
            scores[src_lang] -= 0.5

        return scores

    def rank_candidate_languages(self, bug_dict, attempted_langs=None, top_k=None):
        """
        Ranks target languages and narrows down the space to the top-K candidate languages.
        Excludes previously attempted languages.
        """
        k = top_k if top_k is not None else self.top_k
        attempted = set(attempted_langs or [])

        characteristics = self.predict_characteristics(bug_dict)
        affinity_scores = self._compute_empirical_affinity(characteristics, bug_dict)

        # Incorporate ML model prediction if available
        if self.model is not None:
            try:
                feat = self.extract_features(bug_dict).reshape(1, -1)
                if hasattr(self.model, "predict_proba"):
                    probas = self.model.predict_proba(feat)[0]
                    classes = self.model.classes_
                    for cls_name, prob in zip(classes, probas):
                        if cls_name in affinity_scores:
                            affinity_scores[cls_name] += float(prob) * 3.0
                elif hasattr(self.model, "predict"):
                    pred = self.model.predict(feat)[0]
                    if pred in affinity_scores:
                        affinity_scores[pred] += 2.0
            except Exception as e:
                logging.debug(f"ML inference fallback: {e}")

        # Filter out attempted languages
        candidate_scores = {
            lang: score for lang, score in affinity_scores.items()
            if lang not in attempted
        }

        # If all candidates exhausted, re-allow all target languages except most recent
        if not candidate_scores:
            candidate_scores = affinity_scores.copy()

        # Sort candidate languages by score descending
        sorted_candidates = sorted(candidate_scores.keys(), key=lambda l: candidate_scores[l], reverse=True)
        top_candidates = sorted_candidates[:k]

        # Generate a concise justification explaining why the candidates were narrowed down
        top_names = ", ".join(top_candidates)
        justification = (
            f"Based on predicted bug category '{characteristics['category']}' "
            f"and primary bottleneck '{characteristics['primary_bottleneck']}' "
            f"with difficulty {characteristics['difficulty_score']} and tags {characteristics['algorithmic_focus']}, "
            f"the candidate language space was narrowed to top-{len(top_candidates)} languages: [{top_names}]."
        )

        return {
            "characteristics": characteristics,
            "candidates": top_candidates,
            "all_scores": {l: round(affinity_scores[l], 3) for l in top_candidates},
            "justification": justification
        }

    def predict_and_filter(self, bug_dict, attempted_langs=None, top_k=None):
        """
        Primary interface: Returns (predicted_characteristics, candidate_languages, justification).
        """
        res = self.rank_candidate_languages(bug_dict, attempted_langs, top_k)
        return res["characteristics"], res["candidates"], res["justification"]


# Global singleton instance for easy import across modules
_default_classifier = None

def get_classifier(model_path=None, top_k=3):
    global _default_classifier
    if _default_classifier is None:
        _default_classifier = LightweightBugClassifier(model_path=model_path, top_k=top_k)
    elif top_k != _default_classifier.top_k:
        _default_classifier.top_k = top_k
    return _default_classifier
