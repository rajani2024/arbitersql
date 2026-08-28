"""
Builds the classifier's labeled train/val/test split from the raw
sources and writes train.csv / val.csv / test.csv.

  - Malicious class: SQLiV5.json + Modified_SQL_Dataset.csv, taking
    only the malicious rows (the benign rows in both are non-SQL
    web-form noise). Used in full.
  - Benign class: BIRD (all rows, a fixed resource) + a synthetic
    gap-filling set + WikiSQL. BIRD and the synthetic set are used
    unconditionally; WikiSQL fills the rest up to a count balanced
    against the malicious class. The synthetic gap set targets shapes
    that the text-to-SQL benchmarks under-represent (bare
    ``SELECT *``, real UPDATE/INSERT/DELETE) using generic table and
    column names that do not overlap the banking schema, so the
    "must generalize to an unseen schema" property holds.
  - Spider is not touched here; it is reserved entirely as a held-out
    out-of-domain generalization / false-positive-rate test.

All sources are de-duplicated (whitespace- and case-insensitive) within
and across the class, then the combined labeled data is split
70/15/15 stratified on the label.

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
    """Load the malicious SQL-injection patterns from SQLiV5.json.

    Returns
    -------
    list
        The ``pattern`` strings of records whose ``type`` is ``"sqli"``.

    Example
    -------
    >>> load_malicious_from_sqliv5()[:1]
    ["1' OR '1'='1"]
    """
    with open(SQLIV5_PATH, "r", encoding="utf-8", errors="replace") as f:
        data = json.load(f)
    return [rec["pattern"] for rec in data if rec.get("type") == "sqli" and rec.get("pattern")]


def load_malicious_from_kaggle() -> list:
    """Load the malicious queries (``Label == 1``) from
    Modified_SQL_Dataset.csv.

    Returns
    -------
    list
        The ``Query`` strings for label-1 rows.

    Example
    -------
    >>> load_malicious_from_kaggle()[:1]
    ["1' UNION SELECT ..."]
    """
    df = pd.read_csv(KAGGLE_PATH)
    return df[df["Label"] == 1]["Query"].dropna().astype(str).tolist()


def load_benign_from_bird() -> list:
    """Load every SQL query from the filtered BIRD training file.

    Returns
    -------
    list
        The ``SQL`` strings, one per non-empty JSONL line.

    Example
    -------
    >>> len(load_benign_from_bird())
    6601
    """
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
    """Load every query from the programmatically generated gap-filling
    set.

    Returns
    -------
    list
        The ``query`` column of synthetic_benign_gaps.csv.

    Example
    -------
    >>> load_benign_synthetic_gaps()[:1]
    ['SELECT * FROM orders']
    """
    df = pd.read_csv(SYNTHETIC_GAPS_PATH)
    return df["query"].dropna().astype(str).tolist()


def load_benign_from_wikisql(target_count: int) -> list:
    """Sample ``target_count`` benign queries at random (without
    replacement) from WikiSQL.

    Uses ``pandas.read_parquet``, which requires pyarrow.

    Parameters
    ----------
    target_count : int (required)
        Number of queries to sample.

    Returns
    -------
    list
        The sampled query strings.

    Raises
    ------
    ValueError
        If WikiSQL has fewer than ``target_count`` queries.

    Example
    -------
    >>> len(load_benign_from_wikisql(1000))
    1000
    """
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
    """Normalize a query for de-duplication by collapsing whitespace and
    lower-casing, so entries differing only in spacing or case compare
    equal.

    Parameters
    ----------
    query : str (required)
        The query string.

    Returns
    -------
    str
        The normalized comparison key.

    Example
    -------
    >>> normalize_for_dedup("  SELECT   A  FROM T ")
    'select a from t'
    """
    return re.sub(r"\s+", " ", str(query).strip().lower())


def dedupe(queries: list) -> list:
    """Remove duplicate queries, comparing on ``normalize_for_dedup`` and
    preserving first-seen order.

    Parameters
    ----------
    queries : list (required)
        The query strings.

    Returns
    -------
    list
        The queries with normalized-duplicate and empty entries removed.

    Example
    -------
    >>> dedupe(["SELECT 1", "select  1", "SELECT 2"])
    ['SELECT 1', 'SELECT 2']
    """
    seen = set()
    result = []
    for q in queries:
        key = normalize_for_dedup(q)
        if key and key not in seen:
            seen.add(key)
            result.append(q)
    return result


def main():
    """Assemble the labeled dataset from all sources and write the
    stratified train/val/test CSVs.

    Returns
    -------
    None
        Writes ``train.csv``, ``val.csv`` and ``test.csv`` to
        ``PROCESSED_DIR`` and prints per-step counts and the label
        balance.

    Example
    -------
    >>> main()  # run as a script
    """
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
