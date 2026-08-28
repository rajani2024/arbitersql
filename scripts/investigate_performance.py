"""
Performance investigation for the 3 slow queries identified in
app/pipeline.py's timing output.

Uses EXPLAIN ANALYZE (MySQL 8+) rather than plain EXPLAIN -- plain EXPLAIN
only shows the optimizer's ESTIMATED plan; EXPLAIN ANALYZE actually runs
the query and reports real row counts and real timing per step, which is
what we actually need to diagnose genuine slowness rather than guess at it.

Also checks innodb_buffer_pool_size against actual table sizes -- if the
buffer pool is smaller than the working set, queries fall back to disk
I/O instead of memory, which would explain broad, general slowness
rather than one specific query's plan being bad.

Run as a diagnostic tool (root), not part of the application.

Usage:
    python scripts/investigate_performance.py
"""

import os
from dotenv import load_dotenv
import pymysql

load_dotenv()

QUERIES = {
    "Q1_ca_avg_loan": """
        SELECT AVG(l.loan_amnt) AS avg_loan_amount
        FROM loans l
        JOIN customers c ON l.customer_id = c.customer_id
        WHERE c.addr_state = 'CA'
    """,
    "Q3_largest_late_loans": """
        SELECT l.loan_id, l.customer_id, l.loan_amnt, l.term, l.int_rate,
               l.installment, l.grade, l.sub_grade, l.issue_d, l.loan_status,
               l.purpose, MAX(lp.payment_date) AS last_payment_date
        FROM loans l
        JOIN loan_payments lp ON l.loan_id = lp.loan_id
        WHERE lp.late_flag = 1
        GROUP BY l.loan_id, l.customer_id, l.loan_amnt, l.term, l.int_rate,
                 l.installment, l.grade, l.sub_grade, l.issue_d, l.loan_status, l.purpose
        ORDER BY l.loan_amnt DESC
        LIMIT 5
    """,
    "Q4_high_dti_count": """
        SELECT COUNT(customer_id) AS customers_with_high_dti
        FROM customers
        WHERE dti > 30
    """,
}


def get_root_connection():
    return pymysql.connect(
        host=os.getenv("MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MYSQL_PORT", 3306)),
        user="root",
        password=os.getenv("MYSQL_ROOT_PASSWORD"),
        database=os.getenv("MYSQL_DATABASE"),
        cursorclass=pymysql.cursors.DictCursor,
    )


def main():
    conn = get_root_connection()
    try:
        with conn.cursor() as cur:
            print("=== Buffer pool vs. dataset size ===")
            cur.execute("SHOW VARIABLES LIKE 'innodb_buffer_pool_size'")
            bp_bytes = int(cur.fetchone()["Value"])
            print(f"innodb_buffer_pool_size: {bp_bytes / (1024**3):.2f} GB")

            cur.execute("""
                SELECT table_name AS tbl,
                       ROUND((data_length + index_length) / (1024*1024), 1) AS size_mb
                FROM information_schema.tables
                WHERE table_schema = %s
                ORDER BY size_mb DESC
            """, (os.getenv("MYSQL_DATABASE"),))
            rows = cur.fetchall()
            total_mb = sum(float(r["size_mb"]) for r in rows)
            for r in rows:
                print(f"  {r['tbl']}: {r['size_mb']} MB")
            print(f"  TOTAL dataset size: {total_mb:.1f} MB ({total_mb / 1024:.2f} GB)")
            print(f"  Buffer pool {'COVERS' if bp_bytes / (1024**2) >= total_mb else 'IS SMALLER THAN'} the full dataset")

            for name, sql in QUERIES.items():
                print(f"\n=== EXPLAIN ANALYZE: {name} ===")
                cur.execute(f"EXPLAIN ANALYZE {sql}")
                result = cur.fetchall()
                for row in result:
                    # EXPLAIN ANALYZE returns one column (name varies by
                    # MySQL version) containing the full tree-formatted plan.
                    print(list(row.values())[0])
    finally:
        conn.close()


if __name__ == "__main__":
    main()
