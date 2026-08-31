"""
A small, human-readable tracking layer for pending human-review
escalations. LangGraph's own checkpoint data can answer "who is this
pending for, and why?" only by decoding base64 blobs and its internal
channel vocabulary, so this module stores that information in plain
fields of its own, decoupled from LangGraph's representation. It uses a
plain Redis HASH via a normal ``redis.Redis`` client rather than the
checkpointer machinery or RedisJSON, so it does not depend on the Redis
Stack modules that only the checkpointer needs.
"""

import time
import redis
import os

REDIS_HOST = os.getenv('REDIS_HOST', '127.0.0.1')
REDIS_PORT = os.getenv('REDIS_PORT', 6379)
KEY_PREFIX = "pending_escalation:"


def _get_client():
    """Return a new Redis client configured for the tracker's host/port.

    Returns
    -------
    redis.Redis
        A client with ``decode_responses=True``.

    Example
    -------
    >>> _get_client().ping()
    True
    """
    return redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)


def mark_pending(thread_id: str, question: str, sql: str, role: str, user_id: str, reasoning: str) -> None:
    """Write (or overwrite) the pending-escalation record for a thread.

    Parameters
    ----------
    thread_id : str (required)
        The graph execution's thread id; the record's key.
    question : str (required)
        The original natural-language question.
    sql : str (required)
        The SQL awaiting review.
    role : str (required)
        The requester's role.
    user_id : str (required)
        The requester's identifier.
    reasoning : str (required)
        Why the query was escalated.

    Returns
    -------
    None
        Stores a Redis hash with the given fields plus a ``paused_at``
        UTC timestamp.

    Example
    -------
    >>> mark_pending("t-1", "How many customers?", "SELECT ...", "loan_officer", "u1", "novel access")
    """
    client = _get_client()
    key = f"{KEY_PREFIX}{thread_id}"
    client.hset(key, mapping={
        "thread_id": thread_id,
        "question": question,
        "sql": sql,
        "role": role,
        "user_id": user_id,
        "reasoning": reasoning,
        "paused_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
    })


def get_pending(thread_id: str):
    """Read the pending-escalation record for a thread.

    Parameters
    ----------
    thread_id : str (required)
        The thread id to look up.

    Returns
    -------
    dict | None
        The stored fields, or ``None`` if there is no pending record.

    Example
    -------
    >>> get_pending("t-1")
    {'thread_id': 't-1', 'question': '...', 'sql': '...', 'role': 'loan_officer', ...}
    """
    client = _get_client()
    key = f"{KEY_PREFIX}{thread_id}"
    data = client.hgetall(key)
    return data if data else None


def list_all_pending() -> list:
    """List every pending-escalation record currently stored.

    Returns
    -------
    list
        A list of record dicts, one per pending thread; empty when there
        are none.

    Example
    -------
    >>> list_all_pending()
    [{'thread_id': 't-1', ...}, {'thread_id': 't-2', ...}]
    """
    client = _get_client()
    records = []
    for key in client.scan_iter(match=f"{KEY_PREFIX}*"):
        data = client.hgetall(key)
        if data:
            records.append(data)
    return records


def clear_pending(thread_id: str) -> None:
    """Delete the pending-escalation record for a thread, once it has
    been resolved.

    Parameters
    ----------
    thread_id : str (required)
        The thread id whose record to remove.

    Returns
    -------
    None
        Deletes the Redis key; a no-op if it does not exist.

    Example
    -------
    >>> clear_pending("t-1")
    """
    client = _get_client()
    key = f"{KEY_PREFIX}{thread_id}"
    client.delete(key)


if __name__ == "__main__":
    print("=== Smoke test: mark, check, list, clear ===")
    mark_pending(
        thread_id="smoke-test-thread",
        question="Test question",
        sql="SELECT 1;",
        role="loan_officer",
        user_id="test_user",
        reasoning="Testing the tracker itself.",
    )
    print("Marked pending. Checking...")
    record = get_pending("smoke-test-thread")
    print(f"get_pending result: {record}")
    assert record is not None and record["question"] == "Test question"

    all_pending = list_all_pending()
    print(f"\nlist_all_pending found {len(all_pending)} record(s), including our test one: "
          f"{any(r['thread_id'] == 'smoke-test-thread' for r in all_pending)}")

    clear_pending("smoke-test-thread")
    record_after = get_pending("smoke-test-thread")
    print(f"\nAfter clear_pending, get_pending returns: {record_after}")
    assert record_after is None

    print("\nCONFIRMED: mark / get / list / clear all working correctly.")
