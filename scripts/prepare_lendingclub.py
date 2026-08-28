"""
Prepares the raw Lending Club Kaggle CSV for loading into MySQL. It
reads the multi-GB file in chunks (never holding the whole file in
memory), cleans and reshapes each chunk -- stripping percent signs,
parsing month-year dates, assigning sequential customer/loan ids -- and
appends the result to three staging CSVs matching the schema tables
(customers, credit_profile, loans), ready for bulk loading by
load_data.py.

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

# Rows held in memory per chunk. 200k stays well under 1GB per chunk on
# a typical laptop; lower it on memory errors, raise it with spare RAM.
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
    """Convert a percent-string column (e.g. ``'13.56%'``) to floats.

    Parameters
    ----------
    series : pandas.Series (required)
        The raw column, values like ``'13.56%'`` or missing.

    Returns
    -------
    pandas.Series
        Float values with ``%`` stripped; ``'nan'`` becomes ``None``.

    Example
    -------
    >>> clean_percent(pd.Series(["13.56%", "nan"]))
    0    13.56
    1      NaN
    dtype: float64
    """
    return (
        series.astype(str)
        .str.replace("%", "", regex=False)
        .str.strip()
        .replace({"nan": None})
        .astype(float)
    )


def parse_month_year(series: pd.Series) -> pd.Series:
    """Parse a month-year string column (e.g. ``'Dec-2018'``) to
    datetimes.

    Parameters
    ----------
    series : pandas.Series (required)
        The raw column in ``%b-%Y`` format.

    Returns
    -------
    pandas.Series
        Datetime values; unparseable entries become ``NaT``.

    Example
    -------
    >>> parse_month_year(pd.Series(["Dec-2018"])).dt.date.iloc[0]
    datetime.date(2018, 12, 1)
    """
    return pd.to_datetime(series, format="%b-%Y", errors="coerce")


def process_chunk(chunk: pd.DataFrame, next_id: int):
    """Clean one chunk of raw rows and split it into the three table
    shapes.

    Parameters
    ----------
    chunk : pandas.DataFrame (required)
        A chunk of the raw CSV. Rows missing ``id`` or ``loan_amnt`` are
        dropped.
    next_id : int (required)
        The running customer/loan id counter, carried across chunks so
        ids stay unique and sequential.

    Returns
    -------
    tuple
        ``(customers, credit_profile, loans, next_id)`` DataFrames plus
        the advanced counter; the three DataFrames are ``None`` when the
        chunk had no usable rows.

    Example
    -------
    >>> customers, credit, loans, next_id = process_chunk(raw_chunk, 1)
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
    """Process the raw CSV chunk by chunk and write the three staging
    CSVs.

    Returns
    -------
    None
        Overwrites ``customers.csv``, ``credit_profile.csv`` and
        ``loans.csv`` under ``data/processed/``.

    Raises
    ------
    FileNotFoundError
        If the raw Kaggle CSV is not present at ``RAW_PATH``.

    Example
    -------
    >>> main()  # run as a script
    """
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

        # mode="a" appends each chunk as soon as it is ready, so the full
        # output is never held in memory.
        customers.to_csv(CUSTOMERS_OUT, mode="a", index=False, header=False, na_rep="\\N", lineterminator="\n")
        credit_profile.to_csv(CREDIT_OUT, mode="a", index=False, header=False, na_rep="\\N", lineterminator="\n")
        loans.to_csv(LOANS_OUT, mode="a", index=False, header=False, na_rep="\\N", lineterminator="\n")

        total_rows += len(customers)
        print(f"  chunk {i}: processed, running total {total_rows:,} rows")

    print(f"\nDone. Wrote {total_rows:,} rows to {OUT_DIR}/")
    print("Next: run scripts/load_data.py")


if __name__ == "__main__":
    main()
