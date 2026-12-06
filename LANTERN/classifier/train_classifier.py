"""
train_classifier.py
Trains the lightweight bug classifier using scikit-learn on the xCodeEval APR dataset.
Learns target-language suitability across all 11 LANTERN languages from bug metadata,
execution outcomes, algorithmic tags, and code-structural features.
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

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from classifier.bug_classifier import LightweightBugClassifier


def create_target_label(sample, classifier):
    """
    Determines the optimal cross-language target label using empirical LANTERN
    proficiency, execution outcome, code structure, difficulty, and tags,
    strictly excluding the bug's source language.
    """
    characteristics = classifier.predict_characteristics(sample)
    scores = classifier._compute_empirical_affinity(characteristics, sample)
    src_lang = characteristics["source_language"]
    eligible = {lang: s for lang, s in scores.items() if lang != src_lang}
    return max(eligible.keys(), key=lambda l: eligible[l])


def train(dataset_path=None, output_path=None, n_estimators=150, test_size=0.2):
    import datasets

    if not dataset_path:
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
    X, y = [], []

    print("Extracting features from dataset...")
    for sample in apr_dataset:
        feat = classifier.extract_features(sample)
        label = create_target_label(sample, classifier)
        X.append(feat)
        y.append(label)

    X = np.array(X)
    y = np.array(y)

    print(f"Feature matrix shape: {X.shape} | Distinct target classes: {len(set(y))}")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y if len(set(y)) > 1 else None
    )

    print(f"Training RandomForestClassifier with {n_estimators} trees...")
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=14,
        min_samples_split=4,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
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
        "feature_dim": X.shape[1],
    }
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    joblib.dump(bundle, output_path)
    print(f"Saved trained classifier artifact to: {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train lightweight bug classifier")
    parser.add_argument("--dataset_path", default=None, help="Path to xCodeEval APR dataset")
    parser.add_argument("--output_path", default=None, help="Output path for joblib artifact")
    parser.add_argument("--n_estimators", type=int, default=150, help="Number of trees")
    args = parser.parse_args()

    train(args.dataset_path, args.output_path, args.n_estimators)
