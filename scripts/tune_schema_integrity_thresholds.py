"""
Tunes schema_integrity's is_report_like thresholds (min_tables, min_columns)
against the labeled eval set in eval_data/schema_integrity_eval.json, and
writes the winning combination to config/guardrail_thresholds.json.

To retune against real-world data: replace eval_data/schema_integrity_eval.json
with real, labeled query examples (same {"sql", "expected_report_like"}
format) and rerun this script. schema_integrity.py itself never needs to
change -- it just reads whatever ends up in the config file.

Optimization priority (mirrors the retrieval threshold tuning in
scripts/evaluate_schema_retrieval.py): NEVER misclassify a genuinely
narrow/targeted query as report-like -- doing so would suppress a flag
that should have fired, which is the worse error for a security control.
Among threshold combinations that make zero such misses, pick the one
that correctly recognizes the most genuine reports (minimizing noisy
false flags on legitimate wide/aggregate queries).

Usage:
    python scripts/tune_schema_integrity_thresholds.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "guardrail"))

from query_parser import parse_query
from threshold_config import write_thresholds

EVAL_PATH = Path(__file__).parent.parent / "eval_data" / "schema_integrity_eval.json"

CANDIDATE_MIN_TABLES = [1, 2, 3]
CANDIDATE_MIN_COLUMNS = [3, 4, 5, 6, 7]


def is_report_like(parsed: dict, min_tables: int, min_columns: int) -> bool:
    """Same formula as schema_integrity.compute_schema_integrity(), with
    min_tables/min_columns as parameters instead of fixed config reads --
    lets us sweep candidate values without touching the real module."""
    tables = parsed.get("tables", [])
    columns = parsed.get("columns", [])
    has_group_by = parsed.get("has_group_by", False)
    has_aggregate = parsed.get("has_aggregate", False)

    return has_group_by or has_aggregate or (
        len(tables) >= min_tables
        and (columns == ["*"] or len(columns) >= min_columns)
    )


def load_eval_set():
    with open(EVAL_PATH) as f:
        data = json.load(f)
    return data["examples"]


def evaluate_combo(examples, min_tables, min_columns):
    misses_on_narrow = 0
    correct_on_report = 0
    total_true_report = 0

    for ex in examples:
        parsed = parse_query(ex["sql"])
        predicted = is_report_like(parsed, min_tables, min_columns)
        expected = ex["expected_report_like"]

        if expected is True:
            total_true_report += 1
            if predicted is True:
                correct_on_report += 1
        else:
            if predicted is True:
                misses_on_narrow += 1

    report_recall = correct_on_report / total_true_report if total_true_report else 1.0
    return misses_on_narrow, report_recall


def main():
    examples = load_eval_set()
    print(f"Eval set: {len(examples)} labeled queries\n")
    print(f"{'min_tables':>10} {'min_columns':>12} {'narrow misses':>14} {'report recall':>14}")

    best = None
    for mt in CANDIDATE_MIN_TABLES:
        for mc in CANDIDATE_MIN_COLUMNS:
            misses, recall = evaluate_combo(examples, mt, mc)
            print(f"{mt:>10} {mc:>12} {misses:>14} {recall:>14.0%}")

            if misses == 0 and (best is None or recall > best[2]):
                best = (mt, mc, recall)

    if best is None:
        print("\nWARNING: no combination achieved zero narrow-query misses "
              "on this eval set. Widen the candidate ranges or review the "
              "eval set for label errors.")
        return

    min_tables, min_columns, recall = best
    print(f"\nSelected: min_tables={min_tables}, min_columns={min_columns} "
          f"(0 narrow-query misses, {recall:.0%} report recall)")

    write_thresholds(
        component="schema_integrity",
        values={"min_tables": min_tables, "min_columns": min_columns},
        tuned_from=f"eval_data/schema_integrity_eval.json ({len(examples)} examples)",
    )
    print("Config written to config/guardrail_thresholds.json")


if __name__ == "__main__":
    main()
