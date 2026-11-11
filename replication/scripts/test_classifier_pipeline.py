"""
test_classifier_pipeline.py
Unit & Integration Tests for the Lightweight Bug Characteristics Classifier (RQ4).

Verifies:
1. Bug characteristic extraction & prediction accuracy across bug types.
2. Candidate language space narrowing to top-K (Top-3) and dynamic filtering.
3. Prompt templating and LLM analyzer target scope integration.
4. Compliance validation ensuring the final target language is chosen from candidates.
"""

import os
import sys
import json
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LANTERN_DIR = os.path.join(PROJECT_ROOT, "LANTERN")
if LANTERN_DIR not in sys.path:
    sys.path.append(LANTERN_DIR)

from classifier.bug_classifier import LightweightBugClassifier, get_classifier, ALL_TARGET_LANGUAGES
from middleware import prompt

class TestBugClassifierPipeline(unittest.TestCase):

    def setUp(self):
        self.classifier = get_classifier(top_k=3)

    def test_tle_bug_characteristic_prediction(self):
        """Test that TLE bugs are predicted as Performance/Timeout and routed to compiled fast languages."""
        bug = {
            "bug_source_code": "def solve():\n  for i in range(10**7): pass",
            "lang_cluster": "Python",
            "bug_exec_outcome": "TIME_LIMIT_EXCEEDED",
            "difficulty": 1600,
            "prob_desc_time_limit": "1.0 second",
            "prob_desc_memory_limit": "256 megabytes",
            "tags": ["dp", "greedy"]
        }
        characteristics, candidates, justification = self.classifier.predict_and_filter(bug, attempted_langs=[])
        
        self.assertEqual(characteristics["category"], "Performance / Execution Timeout")
        self.assertIn("Time Complexity", characteristics["primary_bottleneck"])
        self.assertEqual(len(candidates), 3)
        # For Python TLE, high-performance compiled languages should be prioritized
        self.assertTrue(any(lang in candidates for lang in ["C++", "Rust", "Go", "C"]))
        self.assertNotIn("Python", candidates)  # Python should not be top candidate for Python TLE
        for c in candidates:
            self.assertIn(c, ALL_TARGET_LANGUAGES)

    def test_compilation_error_characteristic_prediction(self):
        """Test that Compilation Errors are categorized with syntax/type bottlenecks."""
        bug = {
            "bug_source_code": "int main() { printf(\"%d\", undefined_var); }",
            "lang_cluster": "C",
            "bug_exec_outcome": "COMPILATION_ERROR",
            "difficulty": 900,
            "prob_desc_time_limit": "1.0 second",
            "prob_desc_memory_limit": "256 megabytes",
            "tags": ["implementation"]
        }
        characteristics, candidates, justification = self.classifier.predict_and_filter(bug, attempted_langs=[])
        
        self.assertEqual(characteristics["category"], "Syntax & Type Incompatibility")
        self.assertEqual(len(candidates), 3)
        for c in candidates:
            self.assertIn(c, ALL_TARGET_LANGUAGES)

    def test_attempted_language_filtering(self):
        """Test that previously attempted target languages are excluded from candidate pool."""
        bug = {
            "bug_source_code": "fn main() {}",
            "lang_cluster": "Rust",
            "bug_exec_outcome": "WRONG_ANSWER",
            "difficulty": 1400,
            "tags": ["math"]
        }
        # First query with no attempted languages
        _, cand1, _ = self.classifier.predict_and_filter(bug, attempted_langs=[])
        top_cand = cand1[0]

        # Second query marking the top candidate as already attempted
        _, cand2, _ = self.classifier.predict_and_filter(bug, attempted_langs=[top_cand])
        
        self.assertNotIn(top_cand, cand2, f"{top_cand} was attempted but still appeared in candidates: {cand2}")
        self.assertEqual(len(cand2), 3)

    def test_configurable_top_k(self):
        """Test that candidate pool size adapts to requested top_k."""
        bug = {
            "bug_source_code": "public class Main { public static void main(String[] args) {} }",
            "lang_cluster": "Java",
            "bug_exec_outcome": "RUNTIME_ERROR",
            "difficulty": 1200,
            "tags": ["data structures"]
        }
        _, cand_2, _ = self.classifier.predict_and_filter(bug, top_k=2)
        _, cand_4, _ = self.classifier.predict_and_filter(bug, top_k=4)
        
        self.assertEqual(len(cand_2), 2)
        self.assertEqual(len(cand_4), 4)

    def test_classifier_prompt_rendering(self):
        """Test that prompt.classifier_decision correctly embeds narrowed candidates and predictions."""
        retrieval_dict = {
            "bug_info": "- Bug Language: Python\n- Difficulty: 1500\n- Execution Outcome: TIME_LIMIT_EXCEEDED",
            "predicted_category": "Performance / Execution Timeout",
            "predicted_bottleneck": "Time Complexity (CPU-bound)",
            "predicted_complexity": "Medium",
            "predicted_tags": "['dp', 'greedy']",
            "scope": "[C++, Rust, Go]",
            "classifier_justification": "Filtered to top-3 compiled languages to resolve TLE.",
            "history": "No historical repair data available.",
            "attempted": "[]"
        }
        rendered_prompt = prompt.classifier_decision(retrieval_dict)
        self.assertIsInstance(rendered_prompt, (list, tuple))
        prompt_text = rendered_prompt[0]
        
        # Verify prompt contains critical components
        self.assertIn("Predicted Bug Characteristics (by Lightweight Classifier)", prompt_text)
        self.assertIn("Scope of Target Languages (Narrowed Candidates): [C++, Rust, Go]", prompt_text)
        self.assertIn("Filtered to top-3 compiled languages to resolve TLE.", prompt_text)
        self.assertIn("The target language you select MUST be one of the narrowed candidate languages", prompt_text)

if __name__ == "__main__":
    unittest.main()
