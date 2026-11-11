"""
train_classifier.py
Trains the lightweight bug classifier using scikit-learn on the xCodeEval APR dataset.
Saves the serialized model artifact to LANTERN/classifier/model/bug_classifier.joblib.
"""

import os
import sys
import argparse
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

# Ensure LANTERN path in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from classifier.bug_classifier import LightweightBugClassifier, ALL_TARGET_LANGUAGES

def create_target_label(sample):
    """
    Determines the optimal target language label based on bug execution outcome,
    source language, difficulty, and algorithmic tags.
    """
    outcome = str(sample.get("bug_exec_outcome", "")).strip()
    src_lang = str(sample.get("lang_cluster", sample.get("lang", "")))
    diff = float(sample.get("difficulty", 1000) or 1000)
    tags = set(sample.get("tags", [])) if isinstance(sample.get("tags", []), list) else set()

    # Domain heuristics grounded in the ICSE 2026 LANTERN findings
    if outcome == "TIME_LIMIT_EXCEEDED":
        # TLE bugs benefit most from C++ or Rust
        return "C++" if diff > 1500 else "Rust"
    elif outcome == "MEMORY_LIMIT_EXCEEDED":
        # Memory limit exceeded bugs benefit from low overhead C or Rust
        return "Rust" if "dp" in tags else "C++"
    elif outcome == "COMPILATION_ERROR":
        # Syntax/type bugs benefit from expressive or strictly typed languages
        if src_lang in ["C", "C++"]:
            return "Rust"
        return "Python"
    elif outcome == "RUNTIME_ERROR":
        # Segfaults/bounds errors benefit from memory-safe runtimes
        return "Rust" if src_lang in ["C", "C++"] else "Java"
    else:  # WRONG_ANSWER
        # Algorithmic logic bugs benefit from high LLM proficiency in Python and C++
        if any(t in tags for t in ["dp", "greedy", "math"]):
            return "Python"
        elif any(t in tags for t in ["graphs", "data structures"]):
            return "C++"
        else:
            return "Java" if src_lang != "Java" else "Python"

def train(dataset_path=None, output_path=None, n_estimators=100, test_size=0.2):
    import datasets

    if not dataset_path:
        # Check standard locations
        default_ds = os.path.join(PROJECT_ROOT, "dataset", "apr")
        subset_22 = os.path.join(os.path.dirname(PROJECT_ROOT), "replication", "data", "apr_subset_22")
        dataset_path = default_ds if os.path.exists(default_ds) else subset_22

    if not output_path:
        model_dir = os.path.join(CURRENT_DIR, "model")
        os.makedirs(model_dir, exist_ok=True)
        output_path = os.path.join(model_dir, "bug_classifier.joblib")

    print(f"Loading dataset from: {dataset_path}")
    apr_dataset = datasets.load_from_disk(dataset_path)
    print(f"Total samples: {len(apr_dataset)}")

    classifier = LightweightBugClassifier()
    X = []
    y = []

    print("Extracting features from dataset...")
    for sample in apr_dataset:
        feat = classifier.extract_features(sample)
        label = create_target_label(sample)
        X.append(feat)
        y.append(label)

    X = np.array(X)
    y = np.array(y)

    print(f"Feature matrix shape: {X.shape}")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)

    print(f"Training RandomForestClassifier with {n_estimators} trees...")
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=12,
        min_samples_split=4,
        random_state=42,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))
    print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f}")
    print("\nClassification Report on Test Split:")
    print(classification_report(y_test, model.predict(X_test), zero_division=0))

    bundle = {
        "model": model,
        "classes": model.classes_,
        "feature_dim": X.shape[1]
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(bundle, output_path)
    print(f"Saved trained classifier artifact to: {output_path}")
    return output_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train lightweight bug classifier")
    parser.add_argument("--dataset_path", default=None, help="Path to xCodeEval APR dataset")
    parser.add_argument("--output_path", default=None, help="Output path for joblib artifact")
    parser.add_argument("--n_estimators", type=int, default=100, help="Number of trees")
    args = parser.parse_args()

    train(args.dataset_path, args.output_path, args.n_estimators)
