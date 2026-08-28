"""
Diagnostic that counts rows in each staging CSV two ways: a naive
newline count, and a CSV-aware count that understands quoted fields
with embedded newlines. A mismatch between the two means some rows
contain multi-line fields. If the CSV-aware counts match across files
but MySQL loads fewer rows, the problem is in how ``LOAD DATA`` parses
the file (often a line-terminator mismatch). It also prints the
per-file field-count distribution.

Usage:
    python scripts/diagnose_csv_rowcounts.py
"""

import csv
from pathlib import Path

PROCESSED_DIR = Path("data/processed")
FILES = ["customers.csv", "credit_profile.csv", "loans.csv"]


def naive_line_count(path: Path) -> int:
    """Count physical lines in a file by newline character.

    Parameters
    ----------
    path : pathlib.Path (required)
        The file to count.

    Returns
    -------
    int
        The number of newline-delimited lines; over-counts rows with
        embedded newlines.

    Example
    -------
    >>> naive_line_count(Path("data/processed/customers.csv"))
    2260668
    """
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def csv_aware_row_count(path: Path):
    """Count logical CSV rows and tally how many fields each row has.

    Parameters
    ----------
    path : pathlib.Path (required)
        The CSV file to read.

    Returns
    -------
    tuple
        ``(row_count, field_counts)`` where ``field_counts`` maps a
        field count to the number of rows with that many fields.

    Example
    -------
    >>> csv_aware_row_count(Path("data/processed/customers.csv"))
    (2260668, {11: 2260668})
    """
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
    """Print both row counts and the field-count distribution for each
    staging CSV.

    Returns
    -------
    None
        Writes the comparison to stdout; missing files are skipped.

    Example
    -------
    >>> main()  # run as a script
    """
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
