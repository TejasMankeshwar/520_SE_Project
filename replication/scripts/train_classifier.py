#!/usr/bin/env python3
"""
train_classifier.py
Trains and evaluates the Random Forest and XGBoost target-language classifiers
on the xCodeEval benchmark and prints validation metrics.
"""

import os
import sys
import json

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "LANTERN"))

from analyzer.bug_classifier import train_and_save_classifiers


def main():
    print("Training Random Forest & XGBoost bug classifiers on LANTERN/dataset/apr...")
    metrics = train_and_save_classifiers()
    print("\nClassifier Training & Validation Summary:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
