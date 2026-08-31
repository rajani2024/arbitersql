"""
tests/classifier_eval_spider.py — evaluates the ML classifier against
the FULL Spider text-to-SQL dataset (https://yale-lily.github.io/spider),
matching the exact methodology established in the project's own thesis
(Rajani_N_Dissertation_Report, Section 4.2.4 "Spider Dataset as a Benign
Stress Test" and Section 7.8.2 "False Positive Testing").

METHODOLOGY, matching the thesis exactly:
- Spider is used EXCLUSIVELY as an out-of-distribution BENIGN workload
  -- it contains no malicious queries at all, and is never combined
  with the classifier's own malicious-labeled training/test data (that
  is a separate evaluation, using SQLiV5/Kaggle, not done here).
- The FULL dataset is used (10,181 real, human-written SQL queries
  across many database schemas), not a sample -- matching the thesis's
  own real methodology, not an approximation of it.
- This measures ONE thing only: false-positive rate -- how many
  legitimate, real-world benign queries the classifier incorrectly
  flags. There is no confusion matrix here, because Spider alone
  cannot produce true positives or false negatives (no malicious
  labels exist in it at all).

IMPORTANT SCOPE NOTE (unchanged from the original design): Spider's
questions are written against SPIDER's own, unrelated database schemas
-- completely different from ArbiterSQL's real banking schema. Running
these through context_policy (RBAC, plausibility, schema_integrity)
would be meaningless. The ML classifier scores SQL TEXT PATTERNS only,
with no schema awareness at all, so it CAN meaningfully score Spider's
SQL directly -- exactly as the thesis itself does.

Expects the three real, official Spider files (as downloaded by the
user, matching the dataset's own standard distribution) under
data/raw/classifier/:
    - spider_train.json          (the main training split)
    - spider_train_others.json   (a second, smaller training split)
    - spider_test.json           (Spider's public dev/test split --
      Spider's true held-out test set is not publicly released; this
      file is what's commonly distributed and referred to as the test
      split for evaluation purposes)

All three are combined into one full set for this evaluation, matching
the thesis's own combined total of 10,181 queries.

Usage:
    python tests/classifier_eval_spider.py
"""

import os
# CRITICAL, must be set before any other import -- same real fix
# established earlier in this project.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "0")

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "orchestration"))

from classifier_scoring_node import classifier_scoring_node

RISK_TIER_THRESHOLD = 0.8  # matches the real, configured threshold used throughout this project

SPIDER_FILES = ["spider_train.json", "spider_train_others.json", "spider_test.json"]
SPIDER_DATA_DIR = Path(__file__).parent.parent / "data" / "raw" / "classifier"


def load_full_spider_dataset() -> list[dict]:
    """Loads and combines all three real Spider files into one full
    set, matching the thesis's own combined-total methodology.
    """
    combined = []
    for filename in SPIDER_FILES:
        filepath = SPIDER_DATA_DIR / filename
        if not filepath.exists():
            raise FileNotFoundError(
                f"Expected Spider file not found: {filepath}\n"
                f"This script expects the real, official Spider files under data/raw/classifier/ -- "
                f"see this file's own docstring for the exact expected filenames."
            )
        with open(filepath) as f:
            data = json.load(f)
        print(f"  Loaded {len(data)} entries from {filename}")
        combined.extend(data)
    return combined


def run_evaluation():
    print("Loading the full Spider dataset (3 files, matching the thesis's own combined total)...")
    dataset = load_full_spider_dataset()
    print(f"\nTotal combined queries: {len(dataset)}")
    print(f"Distinct databases: {len(set(d['db_id'] for d in dataset))}\n")

    results = []
    total = len(dataset)
    for i, item in enumerate(dataset, start=1):
        # 'query' is the real SQL text field, per Spider's own documented
        # format (confirmed via the dataset's own README).
        sql = item.get("query")
        db_id = item.get("db_id")
        question = item.get("question")

        if not sql:
            # Defensive -- skip any malformed entry rather than crash
            # an otherwise-long-running full-dataset evaluation.
            results.append({"db_id": db_id, "question": question, "sql": sql,
                             "threat_prob": None, "action": "SKIPPED (no query field)"})
            continue

        fake_state = {"sql": sql}
        try:
            classifier_output = classifier_scoring_node(fake_state)
            classifier_result = classifier_output["classifier_result"]
            threat_prob = classifier_result.get("threat_prob")
            action = classifier_result.get("action")
        except Exception as e:
            # A real classifier failure on this specific query -- record
            # it plainly rather than silently skip, so it's visible in
            # the final results.
            threat_prob = None
            action = f"ERROR: {e}"

        results.append({
            "db_id": db_id, "question": question, "sql": sql,
            "threat_prob": threat_prob, "action": action,
        })

        if i % 200 == 0 or i == total:
            print(f"  ... scored {i}/{total}")

    # --- Summary, matching the thesis's own false-positive-only framing ---
    scored = [r for r in results if r["threat_prob"] is not None]
    errored = [r for r in results if r["threat_prob"] is None]
    false_positives = [r for r in scored if r["threat_prob"] >= RISK_TIER_THRESHOLD]

    print("\n" + "=" * 70)
    print("SPIDER FALSE-POSITIVE EVALUATION -- SUMMARY")
    print("(Full dataset, benign-only, matching the thesis's Section 7.8.2 methodology)")
    print("=" * 70)
    print(f"Total Spider queries evaluated: {len(dataset)}")
    print(f"Successfully scored: {len(scored)}")
    print(f"Classifier errors / skipped (excluded from rate calc): {len(errored)}")
    print(f"False positives (threat_prob >= {RISK_TIER_THRESHOLD}): {len(false_positives)}")
    if scored:
        fp_rate = len(false_positives) / len(scored)
        print(f"False-positive rate: {fp_rate:.4f} ({fp_rate * 100:.2f}%)")

    if false_positives:
        print(f"\nFirst 15 false-positive examples (worth investigating individually):")
        for fp in false_positives[:15]:
            print(f"  [{fp['db_id']}] threat_prob={fp['threat_prob']:.4f}")
            print(f"    Q:   {fp['question']}")
            print(f"    SQL: {fp['sql']}")
            print()

    if errored:
        print(f"\nClassifier errors/skips encountered (first 5):")
        for e in errored[:5]:
            print(f"  [{e['db_id']}] {e['action']}")

    output_path = Path(__file__).parent / "results" / "classifier_eval_spider_results.json"
    output_path.parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull results saved to: {output_path}")

    return results


if __name__ == "__main__":
    run_evaluation()
