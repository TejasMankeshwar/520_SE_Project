"""
bug_classifier.py
Lightweight Bug Characteristics Classifier for LANTERN (RQ4 Extension).

Predicts characteristics of an input bug (category, bottleneck, complexity,
structural signals, algorithmic focus) and narrows the candidate language space
from 11 languages to the top-K most relevant cross-language targets. LANTERN's
LLM analyzer then selects the final target language from these candidates.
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

# Baseline repair proficiency priors normalized from LANTERN ICSE '26 paper (Pass@10)
PAPER_BASE_PRIORS = {
    "PHP": 1.35,
    "Kotlin": 1.30,
    "Ruby": 1.25,
    "Go": 1.25,
    "Python": 1.25,
    "C": 1.10,
    "Rust": 1.05,
    "C#": 1.05,
    "Java": 1.05,
    "Javascript": 0.95,
    "C++": 0.95,
}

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
        self.expected_feature_dim = None
        self._load_model_if_available()

    def _load_model_if_available(self):
        """Attempt to load a pre-trained scikit-learn model artifact if present."""
        default_dir = os.path.dirname(os.path.abspath(__file__))
        lantern_dir = os.path.dirname(default_dir)
        repo_root = os.path.dirname(lantern_dir)
        candidate_paths = []
        if self.model_path:
            candidate_paths.extend([
                self.model_path,
                os.path.join(repo_root, self.model_path),
                os.path.join(lantern_dir, self.model_path),
            ])
        candidate_paths.extend([
            os.path.join(default_dir, "model", "bug_classifier.joblib"),
            os.path.join(default_dir, "model", "bug_classifier.pkl"),
        ])
        for p in candidate_paths:
            if p and os.path.exists(p):
                try:
                    import joblib
                    bundle = joblib.load(p)
                    if isinstance(bundle, dict):
                        self.model = bundle.get("model")
                        self.vectorizer = bundle.get("vectorizer")
                        self.expected_feature_dim = bundle.get("feature_dim")
                    else:
                        self.model = bundle
                    if self.expected_feature_dim is None and hasattr(self.model, "n_features_in_"):
                        self.expected_feature_dim = int(self.model.n_features_in_)
                    logging.info(f"Loaded pre-trained bug classifier from {p}")
                    return
                except Exception as e:
                    logging.warning(f"Could not load classifier artifact from {p}: {e}")

    @staticmethod
    def _parse_time_limit(tl_str):
        if not tl_str:
            return 1.0
        m = re.search(r"([\d\.]+)", str(tl_str))
        return float(m.group(1)) if m else 1.0

    @staticmethod
    def _parse_memory_limit(ml_str):
        if not ml_str:
            return 256.0
        m = re.search(r"([\d\.]+)", str(ml_str))
        if m:
            val = float(m.group(1))
            if "gigabyte" in str(ml_str).lower() or "gb" in str(ml_str).lower():
                val *= 1024.0
            return val
        return 256.0

    @staticmethod
    def _parse_tags(raw_tags):
        if isinstance(raw_tags, str):
            try:
                raw_tags = json.loads(raw_tags)
            except Exception:
                raw_tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
        return list(raw_tags) if isinstance(raw_tags, (list, set, tuple)) else []

    @staticmethod
    def _analyze_code_structure(code):
        """Extract syntactic and structural indicators shared by feature extraction and characteristic prediction."""
        lines = code.split("\n")
        line_count = len(lines)
        code_len = len(code)
        avg_line_len = code_len / max(line_count, 1)

        loop_matches = re.findall(r"\b(for|while|loop)\b", code)
        has_loops = 1 if loop_matches else 0
        has_nested_loops = 1 if (
            len(loop_matches) >= 2
            and re.search(r"\b(for|while)\b[\s\S]{0,160}\b(for|while)\b", code)
        ) else 0
        has_recursion = 1 if re.search(r"\b([a-zA-Z_]\w*)\s*\([^)]*\)\s*\{[^}]*\b\1\s*\(", code) else 0
        has_pointers = 1 if ("*" in code and ("malloc" in code or "free" in code or "->" in code)) else 0
        has_bitwise = 1 if re.search(r"(<<|>>|&|\||\^)", code) else 0
        has_classes = 1 if re.search(r"\b(class|struct|interface)\b", code) else 0
        has_dynamic_collections = 1 if re.search(
            r"\b(vector|List|ArrayList|dict|map|set|Vec|HashMap|unordered_map)\b", code
        ) else 0
        has_large_alloc = 1 if re.search(r"(10\*\*[5-9]|1e[5-9]|100000|1000000|<<\s*2\d)", code) else 0

        return {
            "line_count": line_count,
            "code_len": code_len,
            "avg_line_len": avg_line_len,
            "has_recursion": has_recursion,
            "has_pointers": has_pointers,
            "has_loops": has_loops,
            "has_nested_loops": has_nested_loops,
            "has_bitwise": has_bitwise,
            "has_classes": has_classes,
            "has_dynamic_collections": has_dynamic_collections,
            "has_large_alloc": has_large_alloc,
        }

    def extract_features(self, bug_dict):
        """
        Extracts tabular numerical/categorical and code-structural features
        from an input bug dictionary (45 features total).
        """
        code = str(bug_dict.get("bug_source_code", ""))
        struct = self._analyze_code_structure(code)

        raw_diff = bug_dict.get("difficulty", 1000)
        try:
            difficulty = float(raw_diff) if raw_diff is not None else 1000.0
        except (ValueError, TypeError):
            difficulty = 1000.0

        time_lmt = self._parse_time_limit(bug_dict.get("prob_desc_time_limit", "1 second"))
        mem_lmt = self._parse_memory_limit(bug_dict.get("prob_desc_memory_limit", "256 megabytes"))

        exec_outcome = str(bug_dict.get("bug_exec_outcome", "WRONG_ANSWER")).strip()
        outcome_feats = [1 if exec_outcome == oc else 0 for oc in EXEC_OUTCOMES]

        tag_set = set(self._parse_tags(bug_dict.get("tags", [])))
        tag_feats = [1 if t in tag_set else 0 for t in BENCHMARK_TAGS]

        src_lang = str(bug_dict.get("lang_cluster", bug_dict.get("lang", "Unknown")))
        src_lang_feats = [1 if src_lang == lang else 0 for lang in ALL_TARGET_LANGUAGES]

        feature_vector = np.array([
            struct["line_count"],
            struct["code_len"],
            struct["avg_line_len"],
            struct["has_recursion"],
            struct["has_pointers"],
            struct["has_loops"],
            struct["has_nested_loops"],
            struct["has_bitwise"],
            struct["has_classes"],
            struct["has_dynamic_collections"],
            struct["has_large_alloc"],
            difficulty,
            time_lmt,
            mem_lmt,
        ] + outcome_feats + tag_feats + src_lang_feats, dtype=float)

        return feature_vector

    def predict_characteristics(self, bug_dict):
        """
        Analyzes the bug input and predicts structured bug characteristics:
        - category: high-level fault classification
        - primary_bottleneck: underlying root issue enriched with structural signals
        - complexity_level: Low, Medium, High
        - structural_signals: detected syntactic/algorithmic code patterns
        - algorithmic_focus: dominant problem categories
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
        tags_list = self._parse_tags(bug_dict.get("tags", []))

        code = str(bug_dict.get("bug_source_code", ""))
        struct = self._analyze_code_structure(code)

        structural_signals = []
        if struct["has_nested_loops"]:
            structural_signals.append("nested_loops")
        elif struct["has_loops"]:
            structural_signals.append("iterative_loops")
        if struct["has_recursion"]:
            structural_signals.append("recursion")
        if struct["has_pointers"]:
            structural_signals.append("pointer_arithmetic")
        if struct["has_bitwise"]:
            structural_signals.append("bitwise_ops")
        if struct["has_dynamic_collections"]:
            structural_signals.append("dynamic_collections")
        if struct["has_large_alloc"]:
            structural_signals.append("large_scale_bounds")

        if exec_outcome == "TIME_LIMIT_EXCEEDED":
            category = "Performance / Execution Timeout"
            bottleneck = "Time Complexity & Runtime Overhead (CPU-bound)"
            if struct["has_nested_loops"] or struct["has_large_alloc"]:
                bottleneck += " [Quadratic/Large-Bound Iteration Detected]"
        elif exec_outcome == "MEMORY_LIMIT_EXCEEDED":
            category = "Resource Exhaustion / Memory Limit"
            bottleneck = "Memory Footprint & Deep Recursion / Allocation (RAM-bound)"
            if struct["has_recursion"] or struct["has_dynamic_collections"]:
                bottleneck += " [Recursive/Dynamic Allocation Overhead]"
        elif exec_outcome == "COMPILATION_ERROR":
            category = "Syntax & Type Incompatibility"
            bottleneck = "Type Strictness / Compiler Verification / Missing Declarations"
        elif exec_outcome == "RUNTIME_ERROR":
            category = "Runtime Exception / Memory Safety"
            bottleneck = "Out-of-Bounds Indexing, Null Dereference, or Segmentation Fault"
            if struct["has_pointers"]:
                bottleneck += " [Unsafe Pointer Usage]"
        else:
            category = "Algorithmic & Logic Error"
            bottleneck = "Wrong Output Logic, Boundary Conditions, or Math Formulation"

        if difficulty < 1200 and not struct["has_nested_loops"] and struct["line_count"] < 60:
            complexity = "Low (Simple Implementation/Direct Logic)"
        elif difficulty <= 1700:
            complexity = "Medium (Standard Algorithmic Pattern)"
        else:
            complexity = "High (Advanced Data Structures / Complex Math / Optimization)"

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
            "structural_signals": structural_signals,
            "algorithmic_focus": tags_list if tags_list else ["implementation"],
            "source_language": source_lang,
            "dominant_fix_operation": fix_op,
            "_struct": struct,
        }

    def _compute_empirical_affinity(self, characteristics, bug_dict):
        """
        Computes affinity scores across all 11 target languages based on
        LANTERN empirical proficiency, execution outcomes, structural code signals,
        algorithmic tags, and problem difficulty.
        """
        outcome = str(bug_dict.get("bug_exec_outcome", "WRONG_ANSWER")).strip()
        diff = characteristics["difficulty_score"]
        tags = set(t.lower() for t in characteristics["algorithmic_focus"])
        struct = characteristics.get("_struct", {})

        scores = dict(PAPER_BASE_PRIORS)

        # 1. Execution outcome affinities
        if outcome == "TIME_LIMIT_EXCEEDED":
            scores["C++"] += 3.5
            scores["Rust"] += 3.1
            scores["C"] += 2.7
            scores["Go"] += 2.3
            scores["Java"] += 1.3
            scores["Kotlin"] += 0.8
            scores["Python"] -= 2.2
            scores["Ruby"] -= 2.2
            scores["PHP"] -= 2.0
            scores["Javascript"] -= 1.0
        elif outcome == "MEMORY_LIMIT_EXCEEDED":
            scores["Rust"] += 3.3
            scores["C++"] += 3.1
            scores["C"] += 2.9
            scores["Go"] += 1.9
            scores["Java"] -= 1.2
            scores["Python"] -= 1.4
            scores["Ruby"] -= 1.2
        elif outcome == "COMPILATION_ERROR":
            scores["Python"] += 2.5
            scores["Ruby"] += 1.9
            scores["PHP"] += 1.7
            scores["Kotlin"] += 1.7
            scores["C++"] += 1.6
            scores["Java"] += 1.6
            scores["Go"] += 1.5
            scores["C#"] += 1.4
        elif outcome == "RUNTIME_ERROR":
            scores["Rust"] += 2.8
            scores["Java"] += 2.3
            scores["Go"] += 2.2
            scores["Kotlin"] += 2.0
            scores["Python"] += 1.9
            scores["C#"] += 1.8
            scores["C"] -= 1.6
        else:  # WRONG_ANSWER
            scores["Python"] += 2.5
            scores["PHP"] += 2.2
            scores["Kotlin"] += 2.1
            scores["C++"] += 2.0
            scores["Go"] += 1.9
            scores["Ruby"] += 1.8
            scores["Java"] += 1.7
            scores["Rust"] += 1.5
            scores["C#"] += 1.4

        # 2. Code-structural signal affinities
        if struct.get("has_nested_loops") or struct.get("has_large_alloc"):
            scores["C++"] += 1.1
            scores["Rust"] += 0.9
            scores["Go"] += 0.6
        if struct.get("has_bitwise"):
            scores["C++"] += 1.2
            scores["C"] += 0.9
            scores["Rust"] += 0.9
        if struct.get("has_pointers"):
            scores["Rust"] += 1.4
            scores["Java"] += 0.9
            scores["Go"] += 0.8
            scores["C"] -= 0.8
        if struct.get("has_recursion") and outcome in ("MEMORY_LIMIT_EXCEEDED", "RUNTIME_ERROR"):
            scores["Rust"] += 0.9
            scores["C++"] += 0.7
        if struct.get("has_dynamic_collections"):
            scores["Python"] += 0.7
            scores["Java"] += 0.6
            scores["C++"] += 0.6

        # 3. Algorithmic tags affinities
        if any(t in tags for t in ["dp", "greedy", "math", "number theory", "combinatorics"]):
            scores["Python"] += 1.1
            scores["C++"] += 1.1
            scores["Kotlin"] += 0.8
            scores["Java"] += 0.7
        if any(t in tags for t in ["graphs", "data structures", "sortings", "binary search"]):
            scores["C++"] += 1.3
            scores["Java"] += 1.0
            scores["Rust"] += 0.9
            scores["Go"] += 0.8
        if any(t in tags for t in ["strings", "implementation", "constructive algorithms"]):
            scores["Python"] += 1.2
            scores["PHP"] += 1.0
            scores["Ruby"] += 0.9
            scores["Javascript"] += 0.9
        if "bitmasks" in tags:
            scores["C++"] += 1.3
            scores["C"] += 1.0
            scores["Rust"] += 0.9

        # 4. Difficulty affinity
        if diff > 1700:
            scores["C++"] += 1.3
            scores["Rust"] += 1.0
            scores["Go"] += 0.5
        elif diff < 1200:
            scores["Python"] += 1.0
            scores["PHP"] += 0.7
            scores["Ruby"] += 0.7

        return scores

    def rank_candidate_languages(self, bug_dict, attempted_langs=None, top_k=None):
        """
        Ranks target languages and narrows down the space to the top-K cross-language
        candidates. Excludes both previously attempted languages and the bug's source language.
        """
        k = top_k if top_k is not None else self.top_k
        attempted = set(attempted_langs or [])

        characteristics = self.predict_characteristics(bug_dict)
        src_lang = characteristics["source_language"]
        affinity_scores = self._compute_empirical_affinity(characteristics, bug_dict)

        # Incorporate ML model prediction if feature dimensions match
        if self.model is not None:
            try:
                feat = self.extract_features(bug_dict).reshape(1, -1)
                if self.expected_feature_dim is None or feat.shape[1] == self.expected_feature_dim:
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

        # Exclude both previously attempted languages and the source language itself
        excluded = set(attempted)
        if src_lang in affinity_scores:
            excluded.add(src_lang)

        candidate_scores = {
            lang: score for lang, score in affinity_scores.items()
            if lang not in excluded
        }

        # Graceful fallback if all cross-language candidates were already attempted
        if not candidate_scores:
            candidate_scores = {
                lang: score for lang, score in affinity_scores.items()
                if lang != src_lang
            } or affinity_scores.copy()

        sorted_candidates = sorted(candidate_scores.keys(), key=lambda l: candidate_scores[l], reverse=True)
        top_candidates = sorted_candidates[:k]

        public_characteristics = {k2: v2 for k2, v2 in characteristics.items() if k2 != "_struct"}
        signals_str = ", ".join(public_characteristics["structural_signals"]) or "none"
        top_names = ", ".join(top_candidates)
        justification = (
            f"Based on predicted bug category '{public_characteristics['category']}', "
            f"primary bottleneck '{public_characteristics['primary_bottleneck']}', "
            f"structural signals [{signals_str}], difficulty {public_characteristics['difficulty_score']}, "
            f"and tags {public_characteristics['algorithmic_focus']}, "
            f"the candidate language space (excluding source '{src_lang}') was narrowed to "
            f"top-{len(top_candidates)} languages: [{top_names}]."
        )

        return {
            "characteristics": public_characteristics,
            "candidates": top_candidates,
            "all_scores": {l: round(affinity_scores[l], 3) for l in top_candidates},
            "justification": justification,
        }

    def predict_and_filter(self, bug_dict, attempted_langs=None, top_k=None):
        """
        Primary interface: Returns (predicted_characteristics, candidate_languages, justification).
        """
        res = self.rank_candidate_languages(bug_dict, attempted_langs, top_k)
        return res["characteristics"], res["candidates"], res["justification"]


_default_classifier = None


def get_classifier(model_path=None, top_k=3):
    global _default_classifier
    if _default_classifier is None or (model_path and model_path != _default_classifier.model_path):
        _default_classifier = LightweightBugClassifier(model_path=model_path, top_k=top_k)
    elif top_k != _default_classifier.top_k:
        _default_classifier.top_k = top_k
    return _default_classifier
