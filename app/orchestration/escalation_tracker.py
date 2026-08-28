"""
escalation_tracker.py — a small, deliberately simple, human-readable
tracking layer for pending human-review escalations.

WHY this exists, separate from LangGraph's own checkpoint data: the raw
checkpoint keys are real and correct, but require decoding base64
blobs and understanding LangGraph's internal channel/task vocabulary
just to answer a simple question -- "who is this pending for, and
why?" (confirmed directly, by hand, against real redis-cli output).
This layer stores exactly that, in plain fields we chose ourselves,
decoupled from LangGraph's internal representation (so it won't break
on a library upgrade), and gives Task 6's eventual audit trail a
natural head start.

Uses a plain Redis HASH via a normal redis.Redis client -- deliberately
NOT going through the RedisSaver/checkpointer machinery (this is our
own bookkeeping, not a LangGraph checkpoint), and deliberately NOT
relying on RedisJSON for this piece -- keeps this decoupled from the
Redis Stack requirement that only the checkpointer itself actually needs.
"""

import time
import redis

REDIS_HOST = "localhost"
REDIS_PORT = 6379
KEY_PREFIX = "pending_escalation:"


def _get_client():
    return redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=True)


def mark_pending(thread_id: str, question: str, sql: str, role: str, user_id: str, reasoning: str) -> None:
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
    client = _get_client()
    key = f"{KEY_PREFIX}{thread_id}"
    data = client.hgetall(key)
    return data if data else None


def list_all_pending() -> list:
    client = _get_client()
    records = []
    for key in client.scan_iter(match=f"{KEY_PREFIX}*"):
        data = client.hgetall(key)
        if data:
            records.append(data)
    return records


def clear_pending(thread_id: str) -> None:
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
