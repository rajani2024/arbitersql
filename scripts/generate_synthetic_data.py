"""
Day 2 (continued) — Synthetic data: bank_employees + loan_payments.

Neither table exists in the Kaggle source; both are generated here.

1. bank_employees: small synthetic staff table used by the RBAC/Context
   Policy layer starting Week 2 (teller / loan_officer / auditor /
   support_agent / admin).

2. loan_payments: synthetic monthly installment history via a simplified
   declining-balance amortization schedule. Main lever for reaching
   production-realistic row counts.

   We sample ~1/SAMPLE_MODULO of loans (spread evenly across the ID range,
   not clustered) rather than generating history for all 2.26M loans --
   a deliberate scope decision to keep generation time and disk usage
   reasonable on a laptop while still landing at 10M+ rows. Lower
   SAMPLE_MODULO (e.g. to 2 or 3) if you want to push the scale further.

Usage:
    python scripts/generate_synthetic_data.py
"""

import os
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
from dotenv import load_dotenv
import pymysql
from faker import Faker

load_dotenv()
fake = Faker()

OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PAYMENTS_OUT = OUT_DIR / "loan_payments.csv"

SAMPLE_MODULO = 7               # ~1/7th of loans get payment history
AS_OF_DATE = date(2019, 6, 1)   # fixed reference "today" for the dataset
CHUNK_SIZE = 50_000              # loans read from MySQL per batch
NUM_EMPLOYEES = 60
ROLES = ["teller", "loan_officer", "auditor", "support_agent", "admin"]
ROLE_WEIGHTS = [0.35, 0.30, 0.15, 0.15, 0.05]


def get_connection():
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user="root",
        password=os.getenv("MYSQL_ROOT_PASSWORD"),
        database=os.getenv("MYSQL_DATABASE"),
    )


def _email_from_name(name: str, used_emails: set) -> str:
    """Derives a realistic corporate-style email from the generated name
    (firstname.lastname@arbitersql-bank.com) -- rather than Faker's
    default fake.email(), which produces addresses unrelated to the
    person's actual name in the same row (e.g. name='John Smith' next to
    email='xk29@example.com') -- disconnected-looking for an employee
    directory. Collision-safe: appends a numeric suffix on the rare
    chance two employees generate the same name."""
    slug = name.lower().replace(" ", ".")
    # Strip anything that isn't alphanumeric or a dot -- Faker names can
    # include suffixes ("Jr.") or apostrophes ("O'Brien").
    slug = "".join(c for c in slug if c.isalnum() or c == ".")

    email = f"{slug}@arbitersql-bank.com"
    suffix = 1
    while email in used_emails:
        suffix += 1
        email = f"{slug}{suffix}@arbitersql-bank.com"
    used_emails.add(email)
    return email


def generate_bank_employees(conn):
    print(f"Generating {NUM_EMPLOYEES} synthetic bank employees...")
    rows = []
    used_emails = set()
    for _ in range(NUM_EMPLOYEES):
        role = np.random.choice(ROLES, p=ROLE_WEIGHTS)
        name = fake.name()
        email = _email_from_name(name, used_emails)
        rows.append((name, role, fake.state_abbr(), email))

    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE bank_employees")
        # account_status not included -- relies on the schema's own
        # DEFAULT 'active', consistent with "every new employee starts
        # active" being the schema's job to guarantee, not every caller's.
        cur.executemany(
            "INSERT INTO bank_employees (employee_name, role, branch_state, email) "
            "VALUES (%s, %s, %s, %s)",
            rows,
        )
    conn.commit()
    print(f"  -> bank_employees: {NUM_EMPLOYEES} rows inserted.")


def term_to_months(term_str: str) -> int:
    return int(term_str.strip().split()[0])


def generate_payments_for_chunk(loans_chunk: pd.DataFrame) -> pd.DataFrame:
    """Simplified declining-balance amortization schedule per loan."""
    records = []
    for row in loans_chunk.itertuples(index=False):
        if pd.isna(row.issue_d) or pd.isna(row.term) or pd.isna(row.int_rate):
            continue

        term_months = term_to_months(row.term)
        issue = pd.Timestamp(row.issue_d)
        months_elapsed = (
            (AS_OF_DATE.year - issue.year) * 12 + (AS_OF_DATE.month - issue.month)
        )
        num_payments = max(0, min(term_months, months_elapsed))
        if num_payments == 0:
            continue

        monthly_rate = float(row.int_rate) / 100.0 / 12.0
        balance = float(row.loan_amnt)
        installment = float(row.installment)
        payment_date = issue

        for _ in range(num_payments):
            payment_date = payment_date + pd.DateOffset(months=1)
            interest = balance * monthly_rate
            principal = min(installment - interest, balance)
            balance = max(0.0, balance - principal)
            late = 1 if np.random.random() < 0.05 else 0

            records.append((
                row.loan_id,
                payment_date.date().isoformat(),
                round(installment, 2),
                round(principal, 2),
                round(interest, 2),
                late,
            ))
            if balance <= 0:
                break

    return pd.DataFrame(records, columns=[
        "loan_id", "payment_date", "payment_amount",
        "principal_component", "interest_component", "late_flag",
    ])


def generate_loan_payments(conn):
    PAYMENTS_OUT.unlink(missing_ok=True)

    print(f"Sampling ~1/{SAMPLE_MODULO} of loans for payment history...")
    query = f"""
        SELECT loan_id, loan_amnt, term, int_rate, installment, issue_d
        FROM loans
        WHERE loan_id % {SAMPLE_MODULO} = 0
    """
    total_payments = 0
    total_loans_processed = 0
    for chunk in pd.read_sql(query, conn, chunksize=CHUNK_SIZE):
        payments = generate_payments_for_chunk(chunk)
        if not payments.empty:
            payments.to_csv(
                PAYMENTS_OUT, mode="a", index=False, header=False,
                na_rep="\\N", lineterminator="\n",
            )
            total_payments += len(payments)

        total_loans_processed += len(chunk)
        print(f"  processed {total_loans_processed:,} sampled loans, "
              f"{total_payments:,} payment rows generated so far")

    print(f"\nGenerated {total_payments:,} total payment rows -> {PAYMENTS_OUT}")

    print("Bulk loading loan_payments into MySQL...")
    with conn.cursor() as cur:
        cur.execute("TRUNCATE TABLE loan_payments")
        server_path = "/var/lib/mysql-files/data/processed/loan_payments.csv"
        cur.execute(f"""
            LOAD DATA INFILE '{server_path}'
            INTO TABLE loan_payments
            FIELDS TERMINATED BY ',' OPTIONALLY ENCLOSED BY '"'
            LINES TERMINATED BY '\\n'
            (loan_id, payment_date, payment_amount, principal_component,
             interest_component, late_flag)
        """)
        conn.commit()

        cur.execute("SHOW WARNINGS LIMIT 20")
        warnings = cur.fetchall()
        if warnings:
            print("  Warnings:")
            for level, code, message in warnings:
                print(f"    [{level} {code}] {message}")

        cur.execute("SELECT COUNT(*) FROM loan_payments")
        print(f"  -> loan_payments now has {cur.fetchone()[0]:,} rows.")


def main():
    conn = get_connection()
    try:
        generate_bank_employees(conn)
        generate_loan_payments(conn)
    finally:
        conn.close()
    print("\nDone. Business database is now fully populated.")


if __name__ == "__main__":
    main()
