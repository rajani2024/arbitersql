"""
Tunes provenance_novelty's frequency-gate threshold: the minimum
historical occurrence count for a tag to be treated as "established" and
no longer penalized by cosine similarity purely for being a minority
share of a user's activity mix. It sweeps candidate N values against
the labeled eval set in eval_data/provenance_novelty_eval.json. The
optimization priority is to never classify a genuinely rare count as
established (which would suppress a real novelty signal); among values
with zero such misses, it picks the one recognizing the most
genuinely-established counts, then writes it to the guardrail config.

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
    """Load the labeled provenance-novelty eval examples.

    Returns
    -------
    list
        The ``examples`` list, each item a dict with ``tag_count`` and
        ``expected_established``.

    Example
    -------
    >>> load_eval_set()[0]
    {'tag_count': 78, 'expected_established': True}
    """
    with open(EVAL_PATH) as f:
        return json.load(f)["examples"]


def evaluate_n(examples, n):
    """Score one candidate frequency-gate threshold on the eval set.

    Parameters
    ----------
    examples : list (required)
        The labeled eval examples.
    n : int (required)
        The candidate minimum count; a tag counts as established when
        ``tag_count >= n``.

    Returns
    -------
    tuple
        ``(security_misses, recognition_rate)`` -- the count of rare tags
        wrongly classified as established, and the fraction of genuinely
        established tags recognized.

    Example
    -------
    >>> evaluate_n(examples, 5)
    (0, 0.9)
    """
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
    """Sweep the candidate N values and write the best zero-miss value
    to the guardrail config.

    Returns
    -------
    None
        Prints the sweep table and, unless no value achieved zero
        misses, writes the ``provenance_novelty`` config section.

    Example
    -------
    >>> main()  # run as a script
    """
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
