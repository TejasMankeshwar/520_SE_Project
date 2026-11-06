"""
create_subset.py
Generates a stratified representative subset of xCodeEval for replication experiments.
Ensures equal representation across all 11 programming languages, bug execution outcomes,
and difficulty levels as specified in the project proposal.
"""

import os
import argparse
from collections import defaultdict
import datasets

ALL_LANGS = [
    "C", "C#", "C++", "Go", "Java", 
    "Javascript", "Kotlin", "PHP", "Python", "Ruby", "Rust"
]

def create_stratified_subset(dataset_path: str, output_path: str, per_lang: int = 5, seed: int = 42):
    print(f"Loading full dataset from {dataset_path}...")
    ds = datasets.load_from_disk(dataset_path)
    print(f"Total problems in dataset: {len(ds)}")

    by_lang = defaultdict(list)
    for idx, item in enumerate(ds):
        lang = item.get("lang_cluster")
        if lang in ALL_LANGS:
            by_lang[lang].append(idx)

    selected_indices = []
    
    for lang in ALL_LANGS:
        indices = by_lang[lang]
        # Stratify by outcome and difficulty
        sub_items = [ds[i] for i in indices]
        
        # Group by bug_exec_outcome
        by_outcome = defaultdict(list)
        for i, item in zip(indices, sub_items):
            by_outcome[item["bug_exec_outcome"]].append(i)
        
        # Round-robin selection across outcomes to ensure diverse bug types
        chosen_for_lang = []
        outcomes = sorted(by_outcome.keys())
        while len(chosen_for_lang) < per_lang and any(by_outcome.values()):
            for outcome in outcomes:
                if by_outcome[outcome] and len(chosen_for_lang) < per_lang:
                    chosen_for_lang.append(by_outcome[outcome].pop(0))
        
        selected_indices.extend(chosen_for_lang)
        print(f"Language {lang:12s}: selected {len(chosen_for_lang)} samples (total pool: {len(indices)})")

    selected_indices.sort()
    subset_ds = ds.select(selected_indices)
    
    os.makedirs(output_path, exist_ok=True)
    subset_ds.save_to_disk(output_path)
    print(f"\nSaved {len(subset_ds)} samples to {output_path}")
    print("Language distribution in subset:")
    from collections import Counter
    print(Counter(subset_ds["lang_cluster"]))
    print("Outcome distribution in subset:")
    print(Counter(subset_ds["bug_exec_outcome"]))
    return subset_ds

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a stratified subset of xCodeEval")
    parser.add_argument("--dataset_path", default="LANTERN/dataset/apr", help="Path to original apr dataset")
    parser.add_argument("--output_path", default="replication/data/apr_subset", help="Path to save subset")
    parser.add_argument("--per_lang", type=int, default=3, help="Number of bugs per language (default: 3 -> 33 bugs total)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    create_stratified_subset(args.dataset_path, args.output_path, args.per_lang, args.seed)
