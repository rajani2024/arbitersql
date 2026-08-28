"""
Provenance-novelty detector: it measures how different the current
query's data-category footprint is from a user's historical access
pattern, producing a continuous novelty score in [0, 1]. This is a
behavioral signal about whether an access departs from how a specific
person normally behaves, independent of whether the access is permitted
(which is the role policy's job). A frequency gate suppresses the score
to zero when every tag the query touches is already well established in
the user's history, so a legitimate but minority part of someone's job
does not read as novel.

The module is split into pure functions (cosine similarity, the scoring
core) that need no Redis and can be tested in isolation, and thin
Redis-connected wrappers that read and update the stored tag vector.
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from policy_catalog import get_table_tags
from threshold_config import get_threshold

FREQUENCY_GATE_MIN_COUNT = get_threshold(
    "provenance_novelty", "frequency_gate_min_count", default=4
)


def compute_query_tag_vector(tables: list[str]) -> dict:
    """Build the tag-count vector for a query from the tables it touches.

    Parameters
    ----------
    tables : list[str] (required)
        Table names the query references.

    Returns
    -------
    dict
        Maps tag name to the number of touched tables carrying it; empty
        when no table carries a known tag.

    Example
    -------
    >>> compute_query_tag_vector(["customers", "loans"])
    {'pii': 1, 'financial': 2}
    """
    vector = {}
    for t in tables:
        for tag in get_table_tags(t):
            vector[tag] = vector.get(tag, 0) + 1
    return vector


def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """Compute cosine similarity between two sparse tag-count vectors.

    Parameters
    ----------
    vec_a : dict (required)
        A tag-count vector.
    vec_b : dict (required)
        A tag-count vector.

    Returns
    -------
    float
        Similarity in [0, 1] (tag counts are non-negative, so it never
        goes negative); ``0.0`` if either vector is empty or has zero
        norm.

    Example
    -------
    >>> cosine_similarity({"financial": 2}, {"financial": 4, "pii": 2})
    0.894...
    """
    if not vec_a or not vec_b:
        return 0.0
    all_tags = set(vec_a) | set(vec_b)
    dot = sum(vec_a.get(t, 0) * vec_b.get(t, 0) for t in all_tags)
    norm_a = math.sqrt(sum(v ** 2 for v in vec_a.values()))
    norm_b = math.sqrt(sum(v ** 2 for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_provenance_novelty_from_vectors(query_vector: dict, historical_vector: dict,
                                             grace_period_status: dict = None) -> dict:
    """Score novelty from a query tag vector and a historical tag vector,
    with no Redis dependency.

    A frequency gate is applied on top of cosine similarity: when every
    tag the query touches already has at least ``FREQUENCY_GATE_MIN_COUNT``
    historical occurrences, the pattern counts as established and novelty
    is zero, regardless of what fraction of the user's overall activity
    that tag represents. Otherwise cosine similarity governs. An empty
    ``query_vector`` (no known tables touched) returns zero novelty with
    ``insufficient_data``: there is no query to judge, which is not
    evidence of suspicious behavior.

    Parameters
    ----------
    query_vector : dict (required)
        Tag-count vector for the current query.
    historical_vector : dict (required)
        The user's cumulative historical tag-count vector; empty for a
        cold-start user.
    grace_period_status : dict, optional (default None)
        The dict from ``new_user_grace_period.is_within_new_user_grace_period``.
        When omitted, a cold-start user scores the cautious maximum
        (1.0); when provided and the user is within their grace period, a
        cold-start user scores a lenient 0.0 instead.

    Returns
    -------
    dict
        ``{"novelty_score": float, "cold_start": bool, "frequency_gated":
        bool, "insufficient_data": bool}``, plus
        ``"grace_period_applied"`` on the cold-start paths.

    Example
    -------
    >>> compute_provenance_novelty_from_vectors({"hr": 5}, {"financial": 10, "pii": 5})
    {'novelty_score': 1.0, 'cold_start': False, 'frequency_gated': False, 'insufficient_data': False}
    """
    if not query_vector:
        return {"novelty_score": 0.0, "cold_start": False, "frequency_gated": False, "insufficient_data": True}

    if not historical_vector:
        if grace_period_status and grace_period_status.get("within_grace_period"):
            return {
                "novelty_score": 0.0, "cold_start": True, "frequency_gated": False,
                "insufficient_data": False, "grace_period_applied": True,
            }
        return {
            "novelty_score": 1.0, "cold_start": True, "frequency_gated": False,
            "insufficient_data": False, "grace_period_applied": False,
        }

    all_established = bool(query_vector) and all(
        historical_vector.get(tag, 0) >= FREQUENCY_GATE_MIN_COUNT for tag in query_vector
    )
    if all_established:
        return {"novelty_score": 0.0, "cold_start": False, "frequency_gated": True, "insufficient_data": False}

    similarity = cosine_similarity(query_vector, historical_vector)
    return {"novelty_score": round(1.0 - similarity, 3), "cold_start": False, "frequency_gated": False, "insufficient_data": False}


def compute_provenance_novelty(user_id: str, tables: list[str]) -> dict:
    """Redis-connected entry point: read the user's historical tag vector
    and score the current query's novelty against it.

    Scoring is side-effect free; call ``record_query_for_provenance``
    separately after a query is approved. The new-user grace-period
    lookup is performed only on a cold start, so a user with real history
    incurs no extra MySQL round-trip.

    Parameters
    ----------
    user_id : str (required)
        The requester's identifier.
    tables : list[str] (required)
        Tables the current query touches.

    Returns
    -------
    dict
        The ``compute_provenance_novelty_from_vectors`` result plus
        ``"query_tags"`` and ``"historical_tags"``.

    Example
    -------
    >>> compute_provenance_novelty("teller_demo_1", ["credit_profile"])
    {'novelty_score': 1.0, 'cold_start': False, ..., 'query_tags': {'credit_bureau': 1}, 'historical_tags': {'financial': 40}}
    """
    from session_store import get_tag_vector

    query_vector = compute_query_tag_vector(tables)
    historical_vector = get_tag_vector(user_id)

    grace_period_status = None
    if query_vector and not historical_vector:
        from new_user_grace_period import is_within_new_user_grace_period
        grace_period_status = is_within_new_user_grace_period(user_id)

    result = compute_provenance_novelty_from_vectors(query_vector, historical_vector, grace_period_status)
    result["query_tags"] = query_vector
    result["historical_tags"] = historical_vector
    return result


def record_query_for_provenance(user_id: str, tables: list[str]):
    """Fold an approved query into a user's running tag vector so future
    novelty scores account for it.

    Parameters
    ----------
    user_id : str (required)
        The requester's identifier.
    tables : list[str] (required)
        Tables the approved query touched.

    Returns
    -------
    None
        Updates the user's stored tag vector; a no-op when the query
        touched no tagged tables.

    Example
    -------
    >>> record_query_for_provenance("teller_demo_1", ["loans"])
    """
    from session_store import update_tag_vector

    query_vector = compute_query_tag_vector(tables)
    if query_vector:
        update_tag_vector(user_id, query_vector)


if __name__ == "__main__":
    print("=== Pure-logic tests (synthetic vectors, no Redis) ===\n")
    test_cases = [
        ("cold start (no history), NO grace period check", {"financial": 2}, {}, None),
        ("cold start (no history), WITHIN grace period -- expect LENIENT (0.0)", {"financial": 2}, {},
         {"within_grace_period": True, "reason": "new_account", "account_age_hours": 2.0, "grace_period_hours": 24}),
        ("cold start (no history), PAST grace period -- expect CAUTIOUS (1.0)", {"financial": 2}, {},
         {"within_grace_period": False, "reason": "established_account", "account_age_hours": 500.0, "grace_period_hours": 24}),
        ("identical pattern to history", {"financial": 2, "pii": 1}, {"financial": 4, "pii": 2}, None),
        ("mild shift: same tags, different proportions", {"financial": 1, "credit_bureau": 3}, {"financial": 10, "pii": 5}, None),
        ("total departure: no tag overlap at all", {"hr": 5}, {"financial": 10, "pii": 5}, None),
    ]
    for label, query_vec, hist_vec, grace_status in test_cases:
        result = compute_provenance_novelty_from_vectors(query_vec, hist_vec, grace_status)
        print(f"{label}")
        print(f"  query_tags={query_vec} historical_tags={hist_vec}")
        print(f"  {result}\n")

    print("\n=== Real Redis-backed tests (requires: python scripts/seed_redis_demo_data.py first) ===\n")
    redis_test_cases = [
        ("teller_demo_1", ["loans"], "matches teller's normal pattern -- expect LOW novelty"),
        ("teller_demo_1", ["credit_profile"], "teller touching credit_bureau data -- expect HIGH novelty, out of role norm"),
        ("loan_officer_demo_1", ["credit_profile"], "matches loan officer's normal pattern (they DO use credit_bureau) -- expect LOW novelty"),
        ("auditor_demo_1", ["bank_employees"], "matches auditor's broad normal pattern -- expect LOW novelty"),
        ("support_agent_demo_1", ["credit_profile"], "support agent touching credit_bureau -- expect HIGH novelty, denied_tags in their role policy"),
    ]
    for user_id, tables, expectation in redis_test_cases:
        result = compute_provenance_novelty(user_id, tables)
        print(f"user={user_id} tables={tables}")
        print(f"  expectation: {expectation}")
        print(f"  {result}\n")
