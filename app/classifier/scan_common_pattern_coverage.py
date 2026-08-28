"""
scan_common_pattern_coverage.py — checks a handful of common, everyday
SQL shapes against BOTH training classes, looking for the same kind of
gap found with bare "SELECT * FROM table" (0% representation in either
class, meaning the model's behavior on that shape was essentially a
guess, not a considered judgment).

Run this against the REAL, complete train.csv (malicious + BIRD +
WikiSQL combined) for the full picture -- breaks the benign side down
by source (bird vs. wikisql) too, since a gap might be specific to one
source rather than universal.

Deliberately checks REAL, COMPLETE statements (e.g. a genuine
"UPDATE table SET x=y WHERE z" with a real SET/WHERE clause), not just
bare keyword presence -- we already know the LITERAL WORD "update"
barely appears in the malicious data (a single bare-word probe, not a
real statement); the open, more consequential question is whether
GENUINE, COMPLETE UPDATE/INSERT/DELETE statements are represented as
BENIGN anywhere at all, given our own system legitimately generates
real UPDATE/INSERT for several roles (loan_officer, support_agent, admin).

Usage:
    python app/classifier/scan_common_pattern_coverage.py
"""

import os
import re

import pandas as pd

PROCESSED_DIR = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "processed", "classifier"
)

PATTERNS = {
    "bare_select_star_no_where":
        re.compile(r"^select\s+\*\s+from\s+\w+\s*;?\s*$", re.IGNORECASE),
    "select_star_with_where":
        re.compile(r"select\s+\*\s+from\s+\w+\s+where\b", re.IGNORECASE),
    "select_explicit_cols_no_where":
        re.compile(r"^select\s+(?!\*)[\w,\s]+\s+from\s+\w+\s*;?\s*$", re.IGNORECASE),
    "select_count_aggregate":
        re.compile(r"select\s+count\s*\(", re.IGNORECASE),
    "real_update_statement":
        re.compile(r"^update\s+\w+\s+set\s+.+\bwhere\b", re.IGNORECASE | re.DOTALL),
    "real_insert_statement":
        re.compile(r"^insert\s+into\s+\w+", re.IGNORECASE),
    "real_delete_statement":
        re.compile(r"^delete\s+from\s+\w+", re.IGNORECASE),
}


def scan(queries: list, label: str):
    n = len(queries)
    print(f"\n--- {label} (n={n:,}) ---")
    for name, pattern in PATTERNS.items():
        count = sum(1 for q in queries if pattern.search(str(q).strip()))
        pct = 100 * count / n if n > 0 else 0.0
        flag = "  <-- NEAR-ZERO, WORTH INVESTIGATING" if pct < 0.5 and n >= 100 else ""
        print(f"  {name:32s} {count:6,} / {n:,} ({pct:6.3f}%){flag}")


def main():
    train_path = os.path.join(PROCESSED_DIR, "train.csv")
    print(f"Loading real training data from: {train_path}")
    train_df = pd.read_csv(train_path)
    print(f"  Total rows: {len(train_df):,}")
    print(f"  Label distribution:\n{train_df['label'].value_counts().to_string()}")
    if "source" in train_df.columns:
        print(f"  Source breakdown:\n{train_df['source'].value_counts().to_string()}")

    malicious = train_df[train_df["label"] == 1]["query"].tolist()
    benign = train_df[train_df["label"] == 0]["query"].tolist()

    scan(malicious, "MALICIOUS (label=1)")
    scan(benign, "BENIGN, ALL SOURCES (label=0)")

    if "source" in train_df.columns:
        for source_name in sorted(train_df[train_df["label"] == 0]["source"].unique()):
            subset = train_df[(train_df["label"] == 0) & (train_df["source"] == source_name)]["query"].tolist()
            scan(subset, f"BENIGN, source={source_name!r}")

    print("\n=== Interpretation ===")
    print("Any pattern flagged NEAR-ZERO in BOTH malicious and benign means the model has")
    print("essentially never seen that shape during training at all -- its behavior on real")
    print("examples of that shape is a guess, not a considered judgment (exactly the")
    print("mechanism behind the earlier bare-'SELECT *' false positives on Spider).")
    print("A pattern near-zero in ONLY benign (but present in malicious, or vice versa) is a")
    print("DIFFERENT, more concerning class-imbalance issue worth a closer look separately.")


if __name__ == "__main__":
    main()
