"""
Programmatically generates a small set of generic synthetic benign SQL
examples to fill training-data gaps identified by
scan_common_pattern_coverage.py:

  - real UPDATE/INSERT/DELETE statements, which are near-absent from
    both training classes;
  - bare ``SELECT col FROM table`` and ``SELECT * FROM table`` with no
    WHERE, also near-absent from both classes;
  - ``SELECT * FROM table WHERE ...``, which is far more common in the
    malicious class than the benign class and needs rebalancing.

Generation is pure Python (templates plus random choices from curated
word lists, no LLM calls) using generic cross-domain table and column
names that do not overlap the banking schema, so the classifier still
has to generalize to an unseen schema. The output is written to
synthetic_benign_gaps.csv.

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
    """Return one random literal value, string or numeric.

    Returns
    -------
    str
        An element of ``STRING_VALUES`` or ``NUMERIC_VALUES``.

    Example
    -------
    >>> random_value()
    "'active'"
    """
    return random.choice(STRING_VALUES + NUMERIC_VALUES)


def random_columns(k: int) -> list:
    """Return ``k`` distinct column names sampled at random from
    ``COLUMNS``.

    Parameters
    ----------
    k : int (required)
        Number of columns to sample.

    Returns
    -------
    list
        ``k`` distinct column names.

    Example
    -------
    >>> random_columns(2)
    ['status', 'price']
    """
    return random.sample(COLUMNS, k)


def gen_bare_select_star(n: int) -> list:
    """Generate ``n`` ``SELECT * FROM <table>`` statements with no WHERE.

    Parameters
    ----------
    n : int (required)
        Number of statements to generate.

    Returns
    -------
    list
        The generated query strings (before de-duplication).

    Example
    -------
    >>> gen_bare_select_star(1)
    ['SELECT * FROM orders;']
    """
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        out.append(f"SELECT * FROM {table};")
    return out


def gen_select_star_with_where(n: int) -> list:
    """Generate ``n`` ``SELECT * FROM <table> WHERE <col> = <val>``
    statements, adding benign examples of a shape common in the
    malicious class.

    Parameters
    ----------
    n : int (required)
        Number of statements to generate.

    Returns
    -------
    list
        The generated query strings (before de-duplication).

    Example
    -------
    >>> gen_select_star_with_where(1)
    ["SELECT * FROM orders WHERE status = 'active';"]
    """
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        col = random.choice(COLUMNS)
        val = random_value()
        out.append(f"SELECT * FROM {table} WHERE {col} = {val};")
    return out


def gen_bare_select_explicit_cols(n: int) -> list:
    """Generate ``n`` ``SELECT <cols> FROM <table>`` statements (1-3
    columns) with no WHERE.

    Parameters
    ----------
    n : int (required)
        Number of statements to generate.

    Returns
    -------
    list
        The generated query strings (before de-duplication).

    Example
    -------
    >>> gen_bare_select_explicit_cols(1)
    ['SELECT name, status FROM products;']
    """
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        cols = random_columns(random.randint(1, 3))
        out.append(f"SELECT {', '.join(cols)} FROM {table};")
    return out


def gen_real_update(n: int) -> list:
    """Generate ``n`` complete ``UPDATE <table> SET <col> = <val> WHERE
    <col> = <val>`` statements.

    Parameters
    ----------
    n : int (required)
        Number of statements to generate.

    Returns
    -------
    list
        The generated query strings (before de-duplication).

    Example
    -------
    >>> gen_real_update(1)
    ["UPDATE orders SET status = 'completed' WHERE id = 42;"]
    """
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
    """Generate ``n`` complete ``INSERT INTO <table> (<cols>) VALUES
    (<vals>)`` statements (2-4 columns).

    Parameters
    ----------
    n : int (required)
        Number of statements to generate.

    Returns
    -------
    list
        The generated query strings (before de-duplication).

    Example
    -------
    >>> gen_real_insert(1)
    ["INSERT INTO products (name, price) VALUES ('Jane Doe', 19.99);"]
    """
    out = []
    for _ in range(n):
        table = random.choice(TABLES)
        cols = random_columns(random.randint(2, 4))
        vals = [random_value() for _ in cols]
        out.append(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join(vals)});")
    return out


def gen_real_delete(n: int) -> list:
    """Generate ``n`` complete ``DELETE FROM <table> WHERE <col> =
    <val>`` statements.

    Included for completeness even though the system itself does not
    generate DELETE, since a blind spot on any complete statement shape
    is worth closing.

    Parameters
    ----------
    n : int (required)
        Number of statements to generate.

    Returns
    -------
    list
        The generated query strings (before de-duplication).

    Example
    -------
    >>> gen_real_delete(1)
    ['DELETE FROM tickets WHERE code = 100;']
    """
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
    """Generate examples for every category, de-duplicate across
    categories, and write ``synthetic_benign_gaps.csv``.

    Returns
    -------
    None
        Writes the CSV and prints per-category counts and a sample.

    Example
    -------
    >>> main()  # run as a script
    """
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
