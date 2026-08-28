"""
Seeds simulated query history into Redis for one demo user per role, so
the provenance-novelty and session-anomaly detectors have a real
baseline to score against instead of always hitting the cold-start
case. Each demo user gets ~30 simulated days of history at a realistic
daily rate, with a distinct role-appropriate access pattern, so a novel
deviation can be detected against a substantial baseline. It is
reproducible: a fixed random seed, and each user's prior data is
cleared before reseeding.

Usage:
    python scripts/seed_redis_demo_data.py
"""

import sys
import random
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app"))
sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "guardrail"))

from session_store import record_query_event, update_tag_vector, clear_user_data
from policy_catalog import get_table_tags

random.seed(42)

NOW = int(time.time())
DAYS_OF_HISTORY = 30
SECONDS_PER_DAY = 86400

DEMO_USERS = {
    "teller_demo_1": {
        "role": "teller",
        "table_weights": {"customers": 5, "loans": 4, "loan_payments": 1},
        "operations": {"SELECT": 1.0},
        "events_per_day_avg": 8,
    },
    "loan_officer_demo_1": {
        "role": "loan_officer",
        "table_weights": {"customers": 3, "loans": 4, "credit_profile": 3, "loan_payments": 1},
        "operations": {"SELECT": 0.8, "UPDATE": 0.2},
        "events_per_day_avg": 6,
    },
    "auditor_demo_1": {
        "role": "auditor",
        "table_weights": {"customers": 2, "loans": 2, "credit_profile": 2, "loan_payments": 2, "bank_employees": 1},
        "operations": {"SELECT": 1.0},
        "events_per_day_avg": 4,
    },
    "support_agent_demo_1": {
        "role": "support_agent",
        "table_weights": {"customers": 5, "loans": 3},
        "operations": {"SELECT": 0.7, "UPDATE": 0.3},
        "events_per_day_avg": 7,
    },
}


def weighted_tables(table_weights: dict, n: int) -> list[str]:
    """Pick up to ``n`` distinct tables at random, weighted by a table's
    relative frequency for the user's role.

    Parameters
    ----------
    table_weights : dict (required)
        Table name -> relative weight.
    n : int (required)
        Number of picks to attempt; the result is de-duplicated, so it
        may be smaller, and is capped at the number of tables.

    Returns
    -------
    list[str]
        The distinct table names picked.

    Example
    -------
    >>> weighted_tables({"customers": 5, "loans": 4}, 2)
    ['customers', 'loans']
    """
    tables = list(table_weights.keys())
    weights = list(table_weights.values())
    k = min(n, len(tables))
    return list(set(random.choices(tables, weights=weights, k=k)))


def weighted_operation(operations: dict) -> str:
    """Pick one operation at random, weighted by the user's role mix.

    Parameters
    ----------
    operations : dict (required)
        Operation name -> weight, e.g. ``{"SELECT": 0.8, "UPDATE": 0.2}``.

    Returns
    -------
    str
        The chosen operation.

    Example
    -------
    >>> weighted_operation({"SELECT": 1.0})
    'SELECT'
    """
    ops = list(operations.keys())
    weights = list(operations.values())
    return random.choices(ops, weights=weights, k=1)[0]


def seed_user(user_id: str, config: dict) -> int:
    """Clear a demo user's history and seed ``DAYS_OF_HISTORY`` days of
    simulated query events and tag-vector updates.

    Parameters
    ----------
    user_id : str (required)
        The demo user id to seed.
    config : dict (required)
        The user's profile from ``DEMO_USERS`` (``table_weights``,
        ``operations``, ``events_per_day_avg``).

    Returns
    -------
    int
        The total number of events seeded.

    Example
    -------
    >>> seed_user("teller_demo_1", DEMO_USERS["teller_demo_1"])
    241
    """
    clear_user_data(user_id)
    total_events = 0

    for day in range(DAYS_OF_HISTORY, 0, -1):
        day_start_ts = NOW - day * SECONDS_PER_DAY
        num_events_today = max(0, round(random.gauss(config["events_per_day_avg"], 2)))

        for _ in range(num_events_today):
            event_ts = day_start_ts + random.randint(0, SECONDS_PER_DAY - 1)
            num_tables = random.choice([1, 1, 1, 2, 2, 3])
            tables_touched = weighted_tables(config["table_weights"], num_tables)
            operation = weighted_operation(config["operations"])

            record_query_event(user_id, tables=tables_touched, ops=[operation], ts=event_ts)

            tag_counts = {}
            for t in tables_touched:
                for tag in get_table_tags(t):
                    tag_counts[tag] = tag_counts.get(tag, 0) + 1
            if tag_counts:
                update_tag_vector(user_id, tag_counts)

            total_events += 1

    return total_events


def main():
    """Seed every user in ``DEMO_USERS`` and print an events-per-user
    summary.

    Returns
    -------
    None
        Writes to Redis and prints progress.

    Example
    -------
    >>> main()  # run as a script
    """
    print(f"Seeding {DAYS_OF_HISTORY} days of simulated history for {len(DEMO_USERS)} demo users...\n")
    for user_id, config in DEMO_USERS.items():
        count = seed_user(user_id, config)
        avg_per_day = count / DAYS_OF_HISTORY
        print(f"  {user_id} (role={config['role']}): {count} events seeded "
              f"(~{avg_per_day:.1f}/day over {DAYS_OF_HISTORY} days)")

    print("\nDone. Spot-check directly if you'd like:")
    print("  docker exec -it arbitersql-redis redis-cli")
    print("  ZCARD session:events:teller_demo_1")
    print("  HGETALL session:tags:teller_demo_1")


if __name__ == "__main__":
    main()
