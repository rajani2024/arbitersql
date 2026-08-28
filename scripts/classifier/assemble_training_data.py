"""
assemble_training_data.py — builds the classifier's labeled training
dataset from 5 raw sources, per the design agreed on directly:

  - SQLiV5.json + Modified_SQL_Dataset.csv: MALICIOUS examples only.
    Direct inspection of real samples from both files found the
    benign/valid class in both to be substantially non-SQL web-form-
    input noise -- not representative of real SQL queries, so not used
    at all here. The malicious side showed genuine diversity (union-
    based, boolean/time-blind, error-based, encoded/obfuscated,
    DBMS-specific stacked payloads) and is used in full.

  - WikiSQL (train split) + BIRD (bird23-train-filtered, 6,601 rows) +
    synthetic_benign_gaps.csv: the BENIGN class, from THREE
    deliberately different sources.

    WikiSQL alone made the task trivially separable (a plain
    LogisticRegression on the 27 static features reached ROC-AUC
    1.0000) -- WikiSQL/BIRD are both text-to-SQL benchmarks built from
    natural-language QUESTIONS, which structurally almost never
    translate to certain everyday shapes: scan_common_pattern_coverage.py
    confirmed bare "SELECT * FROM table", bare "SELECT col FROM table",
    and -- most consequentially -- real, complete UPDATE/INSERT/DELETE
    statements are at or near 0% in BOTH the malicious AND benign
    training data. Since our own production system legitimately
    generates real UPDATE/INSERT for several roles, this was a genuine
    blind spot, not just a benchmark artifact. Also found a genuine
    CLASS IMBALANCE (not total absence): "SELECT * FROM table WHERE..."
    is ~80x more common in malicious data (3.96%) than benign (0.045%).

    synthetic_benign_gaps.csv (generate_synthetic_benign_gaps.py)
    directly targets these confirmed gaps -- programmatically generated,
    NO LLM calls, and using GENERIC cross-domain table/column names that
    deliberately do NOT overlap with our real banking schema, preserving
    the "must genuinely generalize to an unseen schema" property already
    established for the rest of the benign data.

    ALL of BIRD (6,601 rows, a fixed resource) and ALL of the synthetic
    gap data are used unconditionally; WikiSQL fills the remaining gap
    to the target benign count.

  - Spider: still deliberately NOT touched anywhere in this script.
    Reserved entirely as a held-out generalization/FPR test -- Spider's
    ~200 databases each have multiple queries, so splitting some into
    train and others from the SAME database into test would leak
    schema-level familiarity even without exact duplicates. Kept fully
    separate for a true, uncompromised out-of-domain check.

Usage:
    python scripts/classifier/assemble_training_data.py
"""

import json
import re
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "classifier")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "classifier")

SQLIV5_PATH = os.path.join(RAW_DIR, "SQLiV5.json")
KAGGLE_PATH = os.path.join(RAW_DIR, "Modified_SQL_Dataset.csv")
WIKISQL_PATH = os.path.join(RAW_DIR, "wikisql_train.parquet")
BIRD_PATH = os.path.join(RAW_DIR, "bird_train.jsonl")
SYNTHETIC_GAPS_PATH = os.path.join(RAW_DIR, "synthetic_benign_gaps.csv")


def load_malicious_from_sqliv5() -> list:
    with open(SQLIV5_PATH, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    return [rec["pattern"] for rec in data if rec.get("type") == "sqli" and rec.get("pattern")]


def load_malicious_from_kaggle() -> list:
    df = pd.read_csv(KAGGLE_PATH)
    return df[df["Label"] == 1]["Query"].dropna().astype(str).tolist()


def load_benign_from_bird() -> list:
    """Loads ALL rows from bird23-train-filtered -- a fixed, limited
    resource (6,601 rows total), no subsampling applied."""
    queries = []
    with open(BIRD_PATH, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sql = rec.get("SQL")
            if sql:
                queries.append(sql)
    return queries


def load_benign_synthetic_gaps() -> list:
    """Loads ALL rows from the programmatically-generated gap-filling
    set (generate_synthetic_benign_gaps.py) -- used unconditionally,
    same as BIRD, since this is a small, deliberately-targeted set."""
    df = pd.read_csv(SYNTHETIC_GAPS_PATH)
    return df["query"].dropna().astype(str).tolist()


def load_benign_from_wikisql(target_count: int) -> list:
    """NOTE: uses pandas.read_parquet(), which needs pyarrow installed
    (pip install pyarrow) -- this specific function could not be tested
    directly (pyarrow isn't installable in the sandbox this was written
    in), unlike everything else in this script, which was tested
    against the real uploaded files."""
    df = pd.read_parquet(WIKISQL_PATH)
    all_queries = df["sql_cmd"].dropna().astype(str).tolist()
    if len(all_queries) < target_count:
        raise ValueError(
            f"WikiSQL only has {len(all_queries):,} queries, but {target_count:,} "
            f"were requested -- lower the target or investigate why the file has fewer rows than expected."
        )
    idx = np.random.choice(len(all_queries), size=target_count, replace=False)
    return [all_queries[i] for i in idx]


def normalize_for_dedup(query: str) -> str:
    """Collapse whitespace + lowercase before comparing -- catches
    near-identical entries differing only in spacing/case, not just
    byte-for-byte exact duplicates."""
    return re.sub(r"\s+", " ", str(query).strip().lower())


def dedupe(queries: list) -> list:
    seen = set()
    result = []
    for q in queries:
        key = normalize_for_dedup(q)
        if key and key not in seen:
            seen.add(key)
            result.append(q)
    return result


def main():
    print("=== Step 1: Loading and combining malicious examples ===")
    sqliv5_malicious = load_malicious_from_sqliv5()
    kaggle_malicious = load_malicious_from_kaggle()
    print(f"  SQLiV5 malicious (raw): {len(sqliv5_malicious):,}")
    print(f"  Kaggle malicious (raw): {len(kaggle_malicious):,}")

    combined_malicious = sqliv5_malicious + kaggle_malicious
    print(f"  Combined (before dedup): {len(combined_malicious):,}")

    deduped_malicious = dedupe(combined_malicious)
    print(f"  Combined (after dedup): {len(deduped_malicious):,}")

    print("\n=== Step 2: Assembling benign examples from BIRD + synthetic gaps + WikiSQL ===")
    target_benign = len(deduped_malicious)
    print(f"  Target benign count (balanced to malicious): {target_benign:,}")

    bird_queries = load_benign_from_bird()
    deduped_bird = dedupe(bird_queries)
    print(f"  BIRD benign (raw): {len(bird_queries):,}  (after defensive dedup: {len(deduped_bird):,})")

    synthetic_queries = load_benign_synthetic_gaps()
    deduped_synthetic = dedupe(synthetic_queries)
    print(f"  Synthetic gap-filling (raw): {len(synthetic_queries):,}  (after defensive dedup: {len(deduped_synthetic):,})")

    remaining_target = max(target_benign - len(deduped_bird) - len(deduped_synthetic), 0)
    print(f"  Remaining gap to fill from WikiSQL: {remaining_target:,}")
    wikisql_queries = load_benign_from_wikisql(remaining_target)
    deduped_wikisql = dedupe(wikisql_queries)
    print(f"  WikiSQL benign sampled: {len(wikisql_queries):,}  (after defensive dedup: {len(deduped_wikisql):,})")

    combined_benign = deduped_bird + deduped_synthetic + deduped_wikisql
    deduped_benign = dedupe(combined_benign)
    print(f"  Combined BIRD+synthetic+WikiSQL (after final cross-source dedup): {len(deduped_benign):,}")
    if len(deduped_benign) < len(combined_benign):
        print(f"  NOTE: {len(combined_benign) - len(deduped_benign)} duplicate(s) found ACROSS sources -- expected to be rare, worth a glance if this number is large.")

    print("\n=== Step 3: Assembling the final labeled dataset ===")
    bird_set = set(normalize_for_dedup(q) for q in deduped_bird)
    synthetic_set = set(normalize_for_dedup(q) for q in deduped_synthetic)
    records = [{"query": q, "label": 1, "source": "malicious"} for q in deduped_malicious]
    for q in deduped_benign:
        key = normalize_for_dedup(q)
        if key in bird_set:
            source = "bird"
        elif key in synthetic_set:
            source = "synthetic_gaps"
        else:
            source = "wikisql"
        records.append({"query": q, "label": 0, "source": source})

    df = pd.DataFrame(records)
    print(f"  Total records: {len(df):,}")
    print(f"  Label distribution:\n{df['label'].value_counts().to_string()}")
    print(f"  Benign source breakdown:\n{df[df['label'] == 0]['source'].value_counts().to_string()}")

    print("\n=== Step 4: Stratified train/val/test split (70/15/15) ===")
    train_df, temp_df = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=RANDOM_SEED)
    val_df, test_df = train_test_split(temp_df, test_size=0.50, stratify=temp_df["label"], random_state=RANDOM_SEED)

    print(f"  Train: {len(train_df):,}  Val: {len(val_df):,}  Test: {len(test_df):,}")
    print(f"  Train label balance:\n{train_df['label'].value_counts(normalize=True).round(3).to_string()}")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    train_df.to_csv(os.path.join(PROCESSED_DIR, "train.csv"), index=False)
    val_df.to_csv(os.path.join(PROCESSED_DIR, "val.csv"), index=False)
    test_df.to_csv(os.path.join(PROCESSED_DIR, "test.csv"), index=False)
    print(f"\nSaved train.csv / val.csv / test.csv to {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
