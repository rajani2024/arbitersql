"""
Redis-backed store for per-user session and behavioral state. It backs
the Context Policy Engine's provenance-novelty and session-anomaly
detectors and rejection_pattern.py's rejection-rate/diversity tracking.
Redis is used rather than an in-memory dict so the history is shared
state visible to every app instance: with per-process state, anomaly
detection would break as soon as a second instance ran behind a load
balancer, each with an inconsistent view of a user's history.

Data model:
- Per-user query history: a Redis SORTED SET, key ``session:events:{user_id}``,
  score = timestamp, member = JSON-encoded ``{ts, tables, ops}``. Sorted
  sets give O(log n) chronological range queries, which is what session
  anomaly detection needs.
- Per-user tag vector (provenance): a Redis HASH, key ``session:tags:{user_id}``,
  field = tag name, value = running count. Incrementally updatable via
  HINCRBYFLOAT and directly readable as a vector for cosine similarity.
- Per-user rejection history: a Redis SORTED SET, key
  ``session:rejections:{user_id}``, score = timestamp, member =
  JSON-encoded ``{ts, reason_category, detail}``. Kept as a separate
  stream from ``session:events`` so that "how often is this user
  querying" and "how often is this user being rejected" stay distinct
  questions.
"""

import os
import json
import time
from dotenv import load_dotenv
import redis

load_dotenv()

_client = None


def _get_client():
    """Return the shared Redis client, creating it on first use.

    Returns
    -------
    redis.Redis
        A client configured from ``REDIS_HOST`` / ``REDIS_PORT`` with
        ``decode_responses=True``.

    Example
    -------
    >>> _get_client().ping()
    True
    """
    global _client
    if _client is None:
        _client = redis.Redis(
            host=os.getenv("REDIS_HOST", "127.0.0.1"),
            port=int(os.getenv("REDIS_PORT", 6379)),
            decode_responses=True,
        )
    return _client


def record_query_event(user_id: str, tables: list[str], ops: list[str], ts: int = None):
    """Append a query event to a user's chronological query history.

    Parameters
    ----------
    user_id : str (required)
        The user the event belongs to.
    tables : list[str] (required)
        Tables the query touched.
    ops : list[str] (required)
        SQL operations in the query, e.g. ``["SELECT"]``.
    ts : int, optional (default None)
        Unix timestamp for the event; the current time is used when
        omitted.

    Returns
    -------
    None
        Adds one member to the user's ``session:events`` sorted set.

    Example
    -------
    >>> record_query_event("demo_teller_1", ["loans", "customers"], ["SELECT"])
    """
    r = _get_client()
    ts = ts or int(time.time())
    event = json.dumps({"ts": ts, "tables": tables, "ops": ops})
    r.zadd(f"session:events:{user_id}", {event: ts})


def get_user_window(user_id: str, since_ts: int = None, limit: int = 1000) -> list[dict]:
    """Return a user's query events in ascending chronological order,
    optionally restricted to events at or after a timestamp.

    When a user has more than ``limit`` matching events, the oldest are
    dropped rather than the newest, since anomaly detection cares about
    recent behavior.

    Parameters
    ----------
    user_id : str (required)
        The user whose history to read.
    since_ts : int, optional (default None)
        Unix timestamp lower bound; all events are returned when omitted.
    limit : int, optional (default 1000)
        Maximum number of events to return, keeping the most recent.

    Returns
    -------
    list[dict]
        Event dicts (``{"ts", "tables", "ops"}``) sorted oldest-first.

    Example
    -------
    >>> get_user_window("demo_teller_1", since_ts=1700000000)
    [{'ts': 1700000005, 'tables': ['loans'], 'ops': ['SELECT']}]
    """
    r = _get_client()
    min_score = since_ts if since_ts is not None else "-inf"
    # ZREVRANGEBYSCORE returns most-recent first, so applying `limit` here
    # drops the oldest events rather than the newest.
    raw = r.zrevrangebyscore(f"session:events:{user_id}", "+inf", min_score, start=0, num=limit)
    events = [json.loads(e) for e in raw]
    events.sort(key=lambda e: e["ts"])  # restore ascending chronological order for callers
    return events


def update_tag_vector(user_id: str, tag_counts: dict):
    """Add to a user's running per-tag access counts, which feed the
    provenance-novelty detector.

    Parameters
    ----------
    user_id : str (required)
        The user whose tag vector to update.
    tag_counts : dict (required)
        Mapping of tag name to increment amount, e.g.
        ``{"financial": 1, "pii": 1}``.

    Returns
    -------
    None
        Applies HINCRBYFLOAT for each tag on the user's
        ``session:tags`` hash.

    Example
    -------
    >>> update_tag_vector("demo_teller_1", {"financial": 1, "pii": 1})
    """
    r = _get_client()
    key = f"session:tags:{user_id}"
    pipe = r.pipeline()
    for tag, count in tag_counts.items():
        pipe.hincrbyfloat(key, tag, count)
    pipe.execute()


def get_tag_vector(user_id: str) -> dict:
    """Return a user's running tag-access vector.

    Parameters
    ----------
    user_id : str (required)
        The user whose tag vector to read.

    Returns
    -------
    dict
        Mapping of tag name to float count. An empty dict means the user
        has no history yet and callers should treat it as the cold-start
        case.

    Example
    -------
    >>> get_tag_vector("demo_teller_1")
    {'financial': 3.0, 'pii': 1.0}
    """
    r = _get_client()
    raw = r.hgetall(f"session:tags:{user_id}")
    return {k: float(v) for k, v in raw.items()}


def get_latest_event_ts(user_id: str) -> int | None:
    """Return the timestamp of a user's most recent recorded query event.

    This lets tests and demos anchor "now" to shortly after a user's last
    seeded event instead of wall-clock time, which drifts between seeding
    and test runs; production code still uses real time for "now".

    Parameters
    ----------
    user_id : str (required)
        The user whose latest event timestamp to read.

    Returns
    -------
    int | None
        The Unix timestamp of the most recent event, or ``None`` if the
        user has no history.

    Example
    -------
    >>> get_latest_event_ts("demo_teller_1")
    1700000005
    """
    r = _get_client()
    latest = r.zrange(f"session:events:{user_id}", -1, -1, withscores=True)
    if not latest:
        return None
    return int(latest[0][1])


def clear_user_data(user_id: str):
    """Delete all stored history for a user: the query-event sorted set,
    the tag hash and the rejection sorted set. Used by seeding and reset
    scripts for reproducible reruns.

    Parameters
    ----------
    user_id : str (required)
        The user whose data to remove.

    Returns
    -------
    None
        Deletes the three Redis keys for that user.

    Example
    -------
    >>> clear_user_data("demo_teller_1")
    """
    r = _get_client()
    r.delete(f"session:events:{user_id}")
    r.delete(f"session:tags:{user_id}")
    r.delete(f"session:rejections:{user_id}")


def clear_rejection_history(user_id: str):
    """Delete only a user's rejection history, leaving ``session:events``
    and ``session:tags`` intact.

    This is the right tool when re-running rejection/severe-action
    scenarios: ``clear_user_data`` would also wipe the user's established
    behavioral history, which can cause an unrelated clean query to
    escalate on provenance-novelty or session-anomaly.

    Parameters
    ----------
    user_id : str (required)
        The user whose rejection history to remove.

    Returns
    -------
    None
        Deletes the user's ``session:rejections`` key.

    Example
    -------
    >>> clear_rejection_history("demo_teller_1")
    """
    r = _get_client()
    r.delete(f"session:rejections:{user_id}")


def record_rejection_event(user_id: str, reason_category: str, detail: str, ts: int = None):
    """Append a rejection event to a user's rejection-specific history,
    which is kept separate from the general query history.

    Called only from the graph's terminal rejection points (rejected_node,
    abandoned_node, cost_rejected_node, and the reject branch of
    resolve_escalation.py), never from the side-effect-free evaluation
    functions, so it records only confirmed outcomes.

    Parameters
    ----------
    user_id : str (required)
        The user the rejection belongs to.
    reason_category : str (required)
        Category of the rejection, e.g. ``"rbac_block"``.
    detail : str (required)
        Human-readable detail about the specific rejection.
    ts : int, optional (default None)
        Unix timestamp; the current time is used when omitted.

    Returns
    -------
    None
        Adds one member to the user's ``session:rejections`` sorted set.

    Example
    -------
    >>> record_rejection_event("demo_teller_1", "rbac_block",
    ...                        "Table 'credit_profile' denied for role 'teller'.")
    """
    r = _get_client()
    ts = ts or int(time.time())
    event = json.dumps({"ts": ts, "reason_category": reason_category, "detail": detail})
    r.zadd(f"session:rejections:{user_id}", {event: ts})


def get_rejection_window(user_id: str, since_ts: int = None, limit: int = 1000) -> list[dict]:
    """Return a user's rejection events in ascending chronological order,
    optionally restricted to events at or after a timestamp.

    Like ``get_user_window``, truncation to ``limit`` drops the oldest
    rejections rather than the newest.

    Parameters
    ----------
    user_id : str (required)
        The user whose rejection history to read.
    since_ts : int, optional (default None)
        Unix timestamp lower bound; all events are returned when omitted.
    limit : int, optional (default 1000)
        Maximum number of events to return, keeping the most recent.

    Returns
    -------
    list[dict]
        Rejection dicts (``{"ts", "reason_category", "detail"}``) sorted
        oldest-first.

    Example
    -------
    >>> get_rejection_window("demo_teller_1")
    [{'ts': 1700000010, 'reason_category': 'rbac_block', 'detail': '...'}]
    """
    r = _get_client()
    min_score = since_ts if since_ts is not None else "-inf"
    raw = r.zrevrangebyscore(f"session:rejections:{user_id}", "+inf", min_score, start=0, num=limit)
    events = [json.loads(e) for e in raw]
    events.sort(key=lambda e: e["ts"])
    return events


if __name__ == "__main__":
    test_user = "demo_teller_1"
    record_query_event(test_user, tables=["loans", "customers"], ops=["SELECT"])
    update_tag_vector(test_user, {"financial": 1, "pii": 1})
    record_rejection_event(test_user, reason_category="rbac_block", detail="Table 'credit_profile' denied for role 'teller'.")

    print("Window:", get_user_window(test_user))
    print("Tag vector:", get_tag_vector(test_user))
    print("Rejection window:", get_rejection_window(test_user))

    print("\nRedis connection and round-trip: OK")
