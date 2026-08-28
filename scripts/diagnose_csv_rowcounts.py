"""
Diagnostic: compare row counts across our staging CSVs two ways.

1. "Naive" count = counting raw newline characters. If a field contains
   an embedded newline (e.g. a multi-line loan title), this OVER-counts,
   because one logical row spans multiple physical lines.

2. "CSV-aware" count = using Python's csv module, which correctly
   understands quoted fields and won't be fooled by a newline inside them.

If loans.csv's CSV-aware count doesn't match customers.csv's count, the
bug is in generation (prepare_lendingclub.py). If the CSV-aware counts
DO match across files but MySQL still loads fewer loans rows, the bug
is in how LOAD DATA is parsing the file (likely a LINES TERMINATED BY
mismatch, e.g. Windows CRLF vs the LF we told MySQL to expect).

Usage:
    python scripts/diagnose_csv_rowcounts.py
"""

import csv
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
FILES = ["customers.csv", "credit_profile.csv", "loans.csv"]


def naive_line_count(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def csv_aware_row_count(path: Path):
    """Returns (row_count, max_field_count, rows_with_unexpected_field_count)."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = 0
        field_counts = {}
        for row in reader:
            rows += 1
            n = len(row)
            field_counts[n] = field_counts.get(n, 0) + 1
        return rows, field_counts


def main():
    for filename in FILES:
        path = PROCESSED_DIR / filename
        if not path.exists():
            print(f"{filename}: not found, skipping")
            continue

        naive = naive_line_count(path)
        csv_rows, field_counts = csv_aware_row_count(path)

        print(f"\n{filename}")
        print(f"  naive newline count : {naive:,}")
        print(f"  csv-aware row count : {csv_rows:,}")
        if naive != csv_rows:
            print(f"  -> MISMATCH: {naive - csv_rows:,} rows likely contain "
                  f"an embedded newline (multi-line field)")
        print(f"  field-count distribution (should be one dominant value): {field_counts}")


if __name__ == "__main__":
    main()
