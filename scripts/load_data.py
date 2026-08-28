"""
Day 2 — Step 2: Bulk-load staged CSVs into MySQL.

Uses LOAD DATA LOCAL INFILE for fast bulk import (see prior version's
comments for why). This version adds two things:

1. TRUNCATEs each target table before loading, so the script is safely
   rerunnable -- important while we're still debugging the pipeline,
   since re-running against already-populated tables would cause
   duplicate-key rows to be silently skipped, muddying any diagnosis.

2. Prints MySQL's actual warnings after each LOAD -- by default, LOAD
   DATA LOCAL INFILE discards problem rows (bad dates, truncated
   strings, duplicate keys, etc.) *silently*. We need to see the real
   reason before we can fix it, not guess.

Usage:
    python scripts/load_data.py
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import pymysql

load_dotenv()

PROCESSED_DIR = Path("data/processed").resolve()

TABLES_IN_LOAD_ORDER = [
    ("customers.csv", "customers",
     "customer_id, emp_title, emp_length, home_ownership, annual_inc, "
     "verification_status, addr_state, zip_code, dti, earliest_cr_line, "
     "application_type"),
    ("credit_profile.csv", "credit_profile",
     "customer_id, fico_range_low, fico_range_high, delinq_2yrs, open_acc, "
     "pub_rec, revol_bal, revol_util, total_acc, mort_acc, "
     "pub_rec_bankruptcies"),
    ("loans.csv", "loans",
     "loan_id, customer_id, loan_amnt, term, int_rate, installment, grade, "
     "sub_grade, issue_d, loan_status, purpose, title"),
]

# Truncate in reverse (child-to-parent) order to respect foreign keys.
TABLES_IN_TRUNCATE_ORDER = ["loans", "credit_profile", "customers"]


def get_connection():
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user="root",
        password=os.getenv("MYSQL_ROOT_PASSWORD"),
        database=os.getenv("MYSQL_DATABASE"),
    )


def main():
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            print("Truncating existing tables for a clean, rerunnable load...")
            cur.execute("SET FOREIGN_KEY_CHECKS = 0")
            for table in TABLES_IN_TRUNCATE_ORDER:
                cur.execute(f"TRUNCATE TABLE {table}")
            cur.execute("SET FOREIGN_KEY_CHECKS = 1")
            conn.commit()

            for filename, table, columns in TABLES_IN_LOAD_ORDER:
                filepath = PROCESSED_DIR / filename
                if not filepath.exists():
                    raise FileNotFoundError(
                        f"{filepath} not found — run "
                        "scripts/prepare_lendingclub.py first."
                    )

                # Server-side path: docker-compose.yml mounts ./data on the
                # host to /var/lib/mysql-files/data inside the container,
                # so the server can read this file directly -- no client
                # streaming involved, which is what was silently truncating
                # the loans.csv load under LOCAL INFILE.
                server_path = f"/var/lib/mysql-files/data/processed/{filename}"

                print(f"\nLoading {filename} into `{table}`...")
                load_sql = f"""
                    LOAD DATA INFILE '{server_path}'
                    INTO TABLE {table}
                    FIELDS TERMINATED BY ','
                    OPTIONALLY ENCLOSED BY '"'
                    LINES TERMINATED BY '\\n'
                    ({columns})
                """
                cur.execute(load_sql)
                conn.commit()

                # Surface exactly what MySQL skipped and why, instead of
                # silently accepting a lower row count.
                cur.execute("SHOW WARNINGS LIMIT 20")
                warnings = cur.fetchall()
                if warnings:
                    print(f"  ⚠ Warnings reported (showing up to 20):")
                    for level, code, message in warnings:
                        print(f"    [{level} {code}] {message}")
                else:
                    print("  No warnings reported.")

                cur.execute(f"SELECT COUNT(*) FROM {table}")
                count = cur.fetchone()[0]
                print(f"  -> `{table}` now has {count:,} rows.")

        print("\nDone.")

    finally:
        conn.close()


if __name__ == "__main__":
    main()
