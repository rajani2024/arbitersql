"""
Session/behavioral state store — Redis-backed.

Used by the Context Policy Engine's provenance-novelty and session-anomaly
detectors (ported from the thesis's user_windows / user_tag_vectors), and
now also by rejection_pattern.py (Task 3 -- rejection-rate/diversity
tracking for the severe-threat escalation path).

Chosen over an in-memory dict specifically for production realism: Redis is
shared state, visible to every app instance, which matters the moment this
runs as more than one process (see chat discussion — an in-memory dict
would silently break session anomaly detection the moment there's a second
instance behind a load balancer, since each instance would have its own,
inconsistent view of a user's history).

Data model:
- Per-user query history: a Redis SORTED SET, key `session:events:{user_id}`,
  score = timestamp, member = JSON-encoded {ts, tables, ops}. Sorted sets
  give O(log n) chronological range queries for free (e.g. "this user's
  queries in the last hour") -- exactly what session anomaly detection needs.
- Per-user tag vector (provenance): a Redis HASH, key `session:tags:{user_id}`,
  field = tag name, value = running count. Incrementally updatable
  (HINCRBYFLOAT), directly readable as a vector for cosine similarity.
- Per-user REJECTION history (NEW, Task 3): a Redis SORTED SET, key
  `session:rejections:{user_id}`, score = timestamp, member = JSON-encoded
  {ts, reason_category, detail}. Deliberately a SEPARATE stream from
  session:events -- that stream tracks ALL queries regardless of outcome;
  mixing rejections into it would make rate/pattern analysis muddy (the
  whole point is distinguishing "how often is this user querying" from
  "how often is this user getting REJECTED", two different questions).
"""

import os
import json
import time
from dotenv import load_dotenv
import redis

load_dotenv()

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = redis.Redis(
            host=os.getenv("REDIS_HOST", "127.0.0.1"),
            port=int(os.getenv("REDIS_PORT", 6379)),
            decode_responses=True,
        )
    return _client


def record_query_event(user_id: str, tables: list[str], ops: list[str], ts: int = None):
    """Append a query event to the user's chronological history."""
    r = _get_client()
    ts = ts or int(time.time())
    event = json.dumps({"ts": ts, "tables": tables, "ops": ops})
    r.zadd(f"session:events:{user_id}", {event: ts})


def get_user_window(user_id: str, since_ts: int = None, limit: int = 1000) -> list[dict]:
    """Chronologically ordered query events for a user, optionally since a timestamp.

    If a user has more than `limit` total events, the OLDEST are dropped,
    not the newest -- critical for anomaly detection, which cares most
    about recent behavior. An earlier version used ascending-order
    ZRANGEBYSCORE with a limit, which silently truncated the MOST RECENT
    events once a user's total history exceeded the limit -- found via a
    real bulk-request burst test where a 25-event burst on top of 224
    baseline events (249 total, over the old default limit=200) went
    completely undetected, because the burst events were the ones being
    dropped.
    """
    r = _get_client()
    min_score = since_ts if since_ts is not None else "-inf"
    # ZREVRANGEBYSCORE: highest score (most recent) first, so truncation
    # under `limit` drops the oldest events, not the newest.
    raw = r.zrevrangebyscore(f"session:events:{user_id}", "+inf", min_score, start=0, num=limit)
    events = [json.loads(e) for e in raw]
    events.sort(key=lambda e: e["ts"])  # restore ascending chronological order for callers
    return events


def update_tag_vector(user_id: str, tag_counts: dict):
    """Increment a user's running tag-access counts (feeds provenance novelty)."""
    r = _get_client()
    key = f"session:tags:{user_id}"
    pipe = r.pipeline()
    for tag, count in tag_counts.items():
        pipe.hincrbyfloat(key, tag, count)
    pipe.execute()


def get_tag_vector(user_id: str) -> dict:
    """A user's running tag-access vector, or {} if the user has no history yet
    (callers should treat an empty vector as the cold-start case, same as
    the thesis's compute_provenance_novelty did)."""
    r = _get_client()
    raw = r.hgetall(f"session:tags:{user_id}")
    return {k: float(v) for k, v in raw.items()}


def get_latest_event_ts(user_id: str) -> int | None:
    """Timestamp of this user's most recent recorded event, or None if
    they have no history. Used to anchor TESTS reproducibly (evaluate
    'now' as shortly after the user's own last simulated event) instead
    of relying on real wall-clock time.time() -- which drifts unpredictably
    between separate script invocations (seeding vs. testing run at
    different real moments) and made session-anomaly test results
    non-reproducible. Production code should still default to real
    time.time() for 'now' -- this helper is specifically for
    testing/demo reproducibility, not a production behavior change."""
    r = _get_client()
    latest = r.zrange(f"session:events:{user_id}", -1, -1, withscores=True)
    if not latest:
        return None
    return int(latest[0][1])


def clear_user_data(user_id: str):
    """Removes all stored history for a user (the event sorted set, the
    tag hash, AND (NEW, Task 3) the rejection sorted set -- so a reset is
    a genuine full reset, not a partial one that leaves stale rejection
    history behind). Used by seeding/reset scripts for reproducible
    reruns -- public, rather than having callers reach into
    _get_client() directly."""
    r = _get_client()
    r.delete(f"session:events:{user_id}")
    r.delete(f"session:tags:{user_id}")
    r.delete(f"session:rejections:{user_id}")


def clear_rejection_history(user_id: str):
    """Removes ONLY a user's rejection history -- session:events and
    session:tags are deliberately left untouched, unlike
    clear_user_data() above.

    Added after a real, concrete need: re-testing individual
    prompt-injection scenarios (tests/test_graph_scenarios.py's Queries
    5-8) after one of them genuinely triggered severe_action_check to
    block the account for real (not a simulation). clear_user_data()
    would have been the wrong tool here -- it would ALSO wipe the
    user's established session_window/tag_vector, silently
    reintroducing the exact bug this project already found and fixed
    once (an accidentally-wiped behavioral history causing an
    unrelated, otherwise-clean query to escalate on
    provenance_novelty/session_anomaly). This isolates the reset to
    exactly the data that needs it."""
    r = _get_client()
    r.delete(f"session:rejections:{user_id}")


def record_rejection_event(user_id: str, reason_category: str, detail: str, ts: int = None):
    """Append a REJECTION event to the user's rejection-specific history
    (NEW, Task 3). Deliberately separate from record_query_event() -- see
    module docstring. Called from every terminal REJECTION point in the
    graph (rejected_node, abandoned_node, cost_rejected_node,
    resolve_escalation.py's reject branch) -- never from the pure
    evaluation functions themselves, same principle as why
    record_query_for_provenance() is only ever called after a REAL
    outcome is known, not buried inside a side-effect-free computation."""
    r = _get_client()
    ts = ts or int(time.time())
    event = json.dumps({"ts": ts, "reason_category": reason_category, "detail": detail})
    r.zadd(f"session:rejections:{user_id}", {event: ts})


def get_rejection_window(user_id: str, since_ts: int = None, limit: int = 1000) -> list[dict]:
    """Chronologically ordered REJECTION events for a user, optionally
    since a timestamp (NEW, Task 3). Same ZREVRANGEBYSCORE-then-sort
    pattern as get_user_window() above, for the identical reason -- if
    truncated, drops the OLDEST rejections, not the newest, since recent
    behavior is what matters."""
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
