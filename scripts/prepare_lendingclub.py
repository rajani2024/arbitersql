"""
Day 2 — Step 1: Prepare Lending Club data for loading into MySQL.

Processes the raw Kaggle CSV in CHUNKS rather than loading the entire
multi-GB file into memory at once. This is the standard approach for
any dataset too large to comfortably fit in RAM -- and at our target
scale (millions of rows), that's the normal case, not an edge case.

Reads the raw CSV, cleans/reshapes it, and splits it into three staging
CSVs matching our schema tables (customers, credit_profile, loans) --
ready for fast bulk loading via LOAD DATA LOCAL INFILE in load_data.py.

Usage:
    python scripts/prepare_lendingclub.py
"""

import pandas as pd
from pathlib import Path

RAW_PATH = Path("data/raw/accepted_2007_to_2018Q4.csv")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CUSTOMERS_OUT = OUT_DIR / "customers.csv"
CREDIT_OUT = OUT_DIR / "credit_profile.csv"
LOANS_OUT = OUT_DIR / "loans.csv"

# How many rows to hold in memory at once. 200k rows is a comfortable size
# for most laptops (well under 1GB per chunk) -- lower this if you still
# hit memory errors, raise it if your machine has plenty of RAM to spare.
CHUNK_SIZE = 200_000

RAW_COLUMNS = [
    "id", "emp_title", "emp_length", "home_ownership", "annual_inc",
    "verification_status", "addr_state", "zip_code", "dti",
    "earliest_cr_line", "application_type",
    "fico_range_low", "fico_range_high", "delinq_2yrs", "open_acc",
    "pub_rec", "revol_bal", "revol_util", "total_acc", "mort_acc",
    "pub_rec_bankruptcies",
    "loan_amnt", "term", "int_rate", "installment", "grade", "sub_grade",
    "issue_d", "loan_status", "purpose", "title",
]


def clean_percent(series: pd.Series) -> pd.Series:
    """Kaggle stores int_rate/revol_util as strings like '13.56%' -- strip the %."""
    return (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace({"nan": None})
        .astype(float)
    )


def parse_month_year(series: pd.Series) -> pd.Series:
    """Kaggle dates are 'Dec-2018' style -- MySQL DATE needs YYYY-MM-DD."""
    return pd.to_datetime(series, format="%b-%Y", errors="coerce")


def process_chunk(chunk: pd.DataFrame, next_id: int):
    """Clean one chunk and split it into the three table shapes.

    next_id: the running customer_id/loan_id counter, carried across
    chunks so IDs stay unique and sequential across the whole file.
    """
    chunk = chunk.dropna(subset=["id", "loan_amnt"]).copy()
    if chunk.empty:
        return None, None, None, next_id

    chunk["int_rate"] = clean_percent(chunk["int_rate"])
    chunk["revol_util"] = clean_percent(chunk["revol_util"])
    chunk["earliest_cr_line"] = parse_month_year(chunk["earliest_cr_line"]).dt.date
    chunk["issue_d"] = parse_month_year(chunk["issue_d"]).dt.date

    n = len(chunk)
    chunk["customer_id"] = range(next_id, next_id + n)
    chunk["loan_id"] = chunk["customer_id"]

    customers = chunk[[
        "customer_id", "emp_title", "emp_length", "home_ownership",
        "annual_inc", "verification_status", "addr_state", "zip_code",
        "dti", "earliest_cr_line", "application_type",
    ]]
    credit_profile = chunk[[
        "customer_id", "fico_range_low", "fico_range_high", "delinq_2yrs",
        "open_acc", "pub_rec", "revol_bal", "revol_util", "total_acc",
        "mort_acc", "pub_rec_bankruptcies",
    ]]
    loans = chunk[[
        "loan_id", "customer_id", "loan_amnt", "term", "int_rate",
        "installment", "grade", "sub_grade", "issue_d", "loan_status",
        "purpose", "title",
    ]]

    return customers, credit_profile, loans, next_id + n


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Expected raw data at {RAW_PATH}. Download from "
            "https://www.kaggle.com/datasets/wordsforthewise/lending-club "
            "(file: accepted_2007_to_2018Q4.csv.gz) and place the extracted "
            "CSV there."
        )

    # Start clean each run, since we append chunk-by-chunk below.
    for f in (CUSTOMERS_OUT, CREDIT_OUT, LOANS_OUT):
        f.unlink(missing_ok=True)

    print(f"Processing {RAW_PATH} in chunks of {CHUNK_SIZE:,} rows...")
    reader = pd.read_csv(
        RAW_PATH,
        usecols=lambda c: c in RAW_COLUMNS,
        chunksize=CHUNK_SIZE,
    )

    next_id = 1
    total_rows = 0
    for i, chunk in enumerate(reader, start=1):
        customers, credit_profile, loans, next_id = process_chunk(chunk, next_id)
        if customers is None:
            continue

        # mode="a" appends -- each chunk is written as soon as it's ready,
        # so at no point do we hold the full output in memory either.
        customers.to_csv(CUSTOMERS_OUT, mode="a", index=False, header=False, na_rep="\\N", lineterminator="\n")
        credit_profile.to_csv(CREDIT_OUT, mode="a", index=False, header=False, na_rep="\\N", lineterminator="\n")
        loans.to_csv(LOANS_OUT, mode="a", index=False, header=False, na_rep="\\N", lineterminator="\n")

        total_rows += len(customers)
        print(f"  chunk {i}: processed, running total {total_rows:,} rows")

    print(f"\nDone. Wrote {total_rows:,} rows to {OUT_DIR}/")
    print("Next: run scripts/load_data.py")


if __name__ == "__main__":
    main()
