"""
Tunes provenance_novelty's frequency gate threshold: the minimum
historical occurrence count for a tag to be treated as "established"
(no longer penalized by cosine similarity purely for being a minority of
a user's overall activity mix).

Surfaced by real testing against seeded demo data: loan_officer_demo_1's
credit_bureau count (78, genuinely substantial) still scored 0.613
novelty because it's a minority share of their overall tag mix relative
to financial (173). A frequency gate fixes this directly -- if a tag has
enough real occurrences, cap novelty low regardless of its proportional
share.

Optimization priority (same pattern as every other threshold in this
project): NEVER classify a genuinely rare/novel count as "established"
-- that would suppress a real novelty signal, the worse error for a
security detector. Among candidate N values achieving zero such misses,
pick the one recognizing the most genuinely-established counts.

Usage:
    python scripts/tune_provenance_novelty_threshold.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

from threshold_config import write_thresholds

EVAL_PATH = Path(__file__).parent.parent / "eval_data" / "provenance_novelty_eval.json"
CANDIDATE_N = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20]


def load_eval_set():
    with open(EVAL_PATH) as f:
        return json.load(f)["examples"]


def evaluate_n(examples, n):
    security_misses = 0
    correct_true = 0
    total_true = 0

    for ex in examples:
        predicted_established = ex["tag_count"] >= n
        expected = ex["expected_established"]

        if expected is True:
            total_true += 1
            if predicted_established:
                correct_true += 1
        else:
            if predicted_established:
                security_misses += 1

    recognition_rate = correct_true / total_true if total_true else 1.0
    return security_misses, recognition_rate


def main():
    examples = load_eval_set()
    print(f"Eval set: {len(examples)} labeled examples\n")
    print(f"{'N':>5} {'security misses':>16} {'established recognition':>25}")

    best_n, best_recognition = None, -1
    for n in CANDIDATE_N:
        misses, recognition = evaluate_n(examples, n)
        print(f"{n:>5} {misses:>16} {recognition:>25.0%}")
        if misses == 0 and recognition > best_recognition:
            best_recognition, best_n = recognition, n

    if best_n is None:
        print("\nWARNING: no N achieved zero security misses -- review the eval set.")
        return

    print(f"\nSelected: N={best_n} (0 security misses, {best_recognition:.0%} established recognition)")

    write_thresholds(
        component="provenance_novelty",
        values={"frequency_gate_min_count": best_n},
        tuned_from=f"eval_data/provenance_novelty_eval.json ({len(examples)} examples)",
    )
    print("Config written to config/guardrail_thresholds.json")


if __name__ == "__main__":
    main()
