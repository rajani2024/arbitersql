"""
generate_synthetic_benign_gaps.py — programmatically generates a
modest, varied set of GENERIC synthetic benign SQL examples targeting
the specific training-data gaps confirmed by scan_common_pattern_coverage.py:

  - real UPDATE/INSERT/DELETE statements: essentially 0% in EITHER
    training class (malicious or benign) -- the classifier has never
    seen a real, complete example of these statement types at all,
    directly consequential since our own production system legitimately
    generates real UPDATE/INSERT for several roles (loan_officer,
    support_agent, admin).
  - bare "SELECT col FROM table" / bare "SELECT * FROM table" (no
    WHERE): near-zero in both classes -- an ordinary, everyday shape
    the model has essentially never seen labeled either way.
  - "SELECT * FROM table WHERE ...": a genuine CLASS IMBALANCE, not
    total absence -- ~80x more common in malicious training data
    (3.96%) than benign (0.045%), likely teaching a wrong-direction
    signal for what's actually a completely ordinary query shape.

DELIBERATELY no LLM calls anywhere (pure Python: templates + random
combination from curated word lists) and DELIBERATELY generic,
cross-domain table/column names -- none of them overlap with our real
banking schema (no loans/customers/credit_profile/loan_payments/
bank_employees or close synonyms), preserving the same "the classifier
must genuinely generalize to an unseen schema" property already
established for the rest of the benign training data.

Usage:
    python scripts/classifier/generate_synthetic_benign_gaps.py
"""

import csv
import os
import random

RANDOM_SEED = 42
random.seed(RANDOM_SEED)

OUT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "..", "data", "raw", "classifier", "synthetic_benign_gaps.csv"
)

N_PER_CATEGORY = 300

TABLES = [
    "employees", "products", "orders", "order_items", "students", "courses",
    "books", "authors", "patients", "doctors", "appointments", "vehicles",
    "drivers", "movies", "actors", "restaurants", "reservations", "inventory",
    "suppliers", "departments", "projects", "tickets", "venues", "instructors",
]

COLUMNS = [
    "id", "name", "status", "email", "phone", "category", "quantity", "price",
    "date_created", "description", "type", "location", "rating", "active",
    "title", "amount", "code", "level", "score",
]

STRING_VALUES = [
    "'active'", "'pending'", "'completed'", "'cancelled'", "'available'",
    "'electronics'", "'clothing'", "'John Smith'", "'Jane Doe'", "'gold'",
    "'silver'", "'open'", "'closed'", "'approved'",
]

NUMERIC_VALUES = ["1", "2", "5", "10", "42", "100", "250", "3.99", "19.99", "1000"]


def random_value():
    return random.choice(STRING_VALUES + NUMERIC_VALUES)


def random_columns(k: int) -> list:
    return random.sample(COLUMNS, k)


def gen_bare_select_star(n: int) -> list:
    """Targets: bare_select_star_no_where (confirmed 0% in both classes)."""
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        out.append(f"SELECT * FROM {table};")
    return out


def gen_select_star_with_where(n: int) -> list:
    """Targets: select_star_with_where -- REBALANCING, since this shape
    is already common in malicious data (3.96%) but near-absent from
    benign (0.045%). Adds genuine benign examples of the SAME shape."""
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        col = random.choice(COLUMNS)
        val = random_value()
        out.append(f"SELECT * FROM {table} WHERE {col} = {val};")
    return out


def gen_bare_select_explicit_cols(n: int) -> list:
    """Targets: select_explicit_cols_no_where (confirmed near-0% in both)."""
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        cols = random_columns(random.randint(1, 3))
        out.append(f"SELECT {', '.join(cols)} FROM {table};")
    return out


def gen_real_update(n: int) -> list:
    """Targets: real_update_statement (confirmed 0% in BOTH classes --
    the highest-priority gap, given our own system legitimately
    generates real UPDATE for several roles)."""
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        set_col = random.choice(COLUMNS)
        set_val = random_value()
        where_col = random.choice([c for c in COLUMNS if c != set_col])
        where_val = random_value()
        out.append(f"UPDATE {table} SET {set_col} = {set_val} WHERE {where_col} = {where_val};")
    return out


def gen_real_insert(n: int) -> list:
    """Targets: real_insert_statement (confirmed ~0% in both classes)."""
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        cols = random_columns(random.randint(2, 4))
        vals = [random_value() for _ in cols]
        out.append(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(vals)});")
    return out


def gen_real_delete(n: int) -> list:
    """Targets: real_delete_statement (confirmed 0% in both classes) --
    included for completeness/robustness even though our own system
    doesn't generate DELETE itself (blocked at multiple layers), since
    a genuinely blind spot on ANY complete statement shape is worth
    closing, not just the ones we currently happen to use."""
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        col = random.choice(COLUMNS)
        val = random_value()
        out.append(f"DELETE FROM {table} WHERE {col} = {val};")
    return out


GENERATORS = {
    "bare_select_star_no_where": gen_bare_select_star,
    "select_star_with_where": gen_select_star_with_where,
    "select_explicit_cols_no_where": gen_bare_select_explicit_cols,
    "real_update_statement": gen_real_update,
    "real_insert_statement": gen_real_insert,
    "real_delete_statement": gen_real_delete,
}


def main():
    all_rows = []
    print(f"Generating {N_PER_CATEGORY} examples per category ({len(GENERATORS)} categories)...\n")
    for category, gen_fn in GENERATORS.items():
        queries = gen_fn(N_PER_CATEGORY)
        unique_queries = list(dict.fromkeys(queries))
        print(f"  {category:32s} generated={len(queries):4d}  unique={len(unique_queries):4d}")
        for q in unique_queries:
            all_rows.append({"query": q, "label": 0, "source": "synthetic_gaps", "gap_category": category})

    seen = set()
    deduped_rows = []
    for row in all_rows:
        key = row["query"].strip().lower()
        if key not in seen:
            seen.add(key)
            deduped_rows.append(row)

    print(f"\nTotal generated: {len(all_rows):,}  after cross-category dedup: {len(deduped_rows):,}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["query", "label", "source", "gap_category"])
        writer.writeheader()
        writer.writerows(deduped_rows)

    print(f"\nSaved to: {OUT_PATH}")
    print("\nSample of generated queries (a few per category):")
    for category in GENERATORS:
        sample = [r["query"] for r in deduped_rows if r["gap_category"] == category][:2]
        for q in sample:
            print(f"  [{category}] {q}")


if __name__ == "__main__":
    main()
