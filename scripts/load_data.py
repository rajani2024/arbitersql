"""
Bulk-loads the staged CSVs (customers, credit_profile, loans) into
MySQL with server-side ``LOAD DATA INFILE``. Each target table is
truncated first, in child-to-parent order, so the script is safely
rerunnable, and MySQL's warnings are printed after each load, since
``LOAD DATA`` otherwise discards problem rows (bad dates, truncated
strings, duplicate keys) silently. The CSVs are read from the container
path that docker-compose.yml mounts, so the server reads the files
directly with no client streaming.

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
    """Open a root pymysql connection to the configured database.

    Returns
    -------
    pymysql.connections.Connection
        A connection as ``root`` to ``MYSQL_DATABASE``, using host/port
        from the environment.

    Example
    -------
    >>> conn = get_connection()
    """
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user="root",
        password=os.getenv("MYSQL_ROOT_PASSWORD"),
        database=os.getenv("MYSQL_DATABASE"),
    )


def main():
    """Truncate the target tables and bulk-load each staged CSV, printing
    warnings and the resulting row count per table.

    Returns
    -------
    None
        Writes to the database and prints progress.

    Raises
    ------
    FileNotFoundError
        If a staged CSV is missing (run prepare_lendingclub.py first).

    Example
    -------
    >>> main()  # run as a script
    """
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

                # docker-compose.yml mounts ./data to
                # /var/lib/mysql-files/data in the container, so the
                # server reads this file directly with no client
                # streaming.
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

                # Surface exactly what MySQL skipped and why.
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
