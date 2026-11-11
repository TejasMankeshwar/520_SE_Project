"""
test_decide_classifier.py
Integration test for analyzer/decide.py in classifier_reasoning mode.
Verifies that:
1. decide.run predicts bug characteristics and narrows candidate languages to top-K.
2. The decide JSON files store candidate_languages and predicted_characteristics.
3. build_target_db parses decision.json and enforces candidate validity.
"""

import os
import sys
import json
import shutil

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LANTERN_DIR = os.path.join(PROJECT_ROOT, "LANTERN")
if LANTERN_DIR not in sys.path:
    sys.path.append(LANTERN_DIR)

# Set mock env vars
os.environ.setdefault("API_KEY", "mock-key")
os.environ.setdefault("API_BASE", "http://localhost:11434/v1")
os.environ.setdefault("MODEL_NAME", "mock-model")

import datasets
from analyzer import decide
from middleware import retrieval

def run_test():
    test_dir = os.path.join(PROJECT_ROOT, "replication", "results", ".test_classifier_decide")
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir)
    os.makedirs(test_dir, exist_ok=True)

    dataset_path = os.path.join(PROJECT_ROOT, "replication", "data", "apr_subset_22")
    ds = datasets.load_from_disk(dataset_path)
    
    # Pick 2 sample bugs (e.g. C# and Python)
    samples = [ds[0], ds[1]]
    unfixed_ids = {s["bug_code_uid"]: s["lang_cluster"] for s in samples}

    iter_1_dir = os.path.join(test_dir, "iter_1")
    os.makedirs(iter_1_dir, exist_ok=True)
    with open(os.path.join(iter_1_dir, "unfixed.json"), "w") as f:
        json.dump(unfixed_ids, f)

    # Fake initial direct repair evaluation files so retrieval.init_vec_db can initialize
    eval_dir = os.path.join(test_dir, "eval_apr_val_execeval")
    os.makedirs(eval_dir, exist_ok=True)
    with open(os.path.join(eval_dir, "base_eval.jsonl"), "w") as f:
        for s in ds:
            line = json.dumps({"source_data": {"bug_code_uid": s["bug_code_uid"]}})
            f.write(line + "\n")

    print(f"Running decide.run in classifier_reasoning mode on {len(unfixed_ids)} bugs...")
    decide.run(
        base_dir=test_dir,
        num_proc=1,
        dry_run=1,
        it=1,
        mode="classifier_reasoning",
        hist_top_k=2,
        dataset_path=dataset_path
    )

    # Verify decide directory contents
    dec_dir = os.path.join(iter_1_dir, "decide")
    dec_files = [f for f in os.listdir(dec_dir) if f.endswith(".json")]
    print(f"Decide output files created: {len(dec_files)}")
    assert len(dec_files) == 2, f"Expected 2 decide files, got {len(dec_files)}"

    # Inspect one decide file
    with open(os.path.join(dec_dir, dec_files[0]), "r") as f:
        data = json.load(f)

    assert "candidate_languages" in data, "candidate_languages missing from output"
    assert "predicted_characteristics" in data, "predicted_characteristics missing from output"
    
    candidates = data["candidate_languages"]
    characteristics = data["predicted_characteristics"]
    
    print(f"\nSample Bug: {data['source_data']['bug_code_uid']} ({data['source_data']['lang_cluster']})")
    print(f"Predicted Characteristics: {json.dumps(characteristics, indent=2)}")
    print(f"Narrowed Candidates (Top-{len(candidates)}): {candidates}")
    print(f"Prompt Scope verified in prompt text: {'[' + ', '.join(candidates) + ']' in data['oai_response']['prompt']}")

    # Build target db
    target_db = retrieval.build_target_db(test_dir, 1)
    print(f"\nTarget DB built: {target_db}")
    for uid, chosen_lang in target_db.items():
        print(f"Bug {uid} -> Final Selected Target Language: '{chosen_lang}'")
        assert chosen_lang in ["C", "C#", "C++", "Go", "Java", "Javascript", "Kotlin", "PHP", "Python", "Ruby", "Rust"]

    # Clean up
    shutil.rmtree(test_dir)
    print("\nALL DECIDE CLASSIFIER INTEGRATION TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_test()
