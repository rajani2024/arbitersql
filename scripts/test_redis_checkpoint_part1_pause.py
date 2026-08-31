"""
Part 1 of 2: proves Redis checkpointing survives an actual process
restart. It builds a minimal two-node graph, invokes it with a fixed
thread id so it pauses on ``interrupt()``, and then this process exits.
Run test_redis_checkpoint_part2_resume.py afterward as a fresh, separate
process to confirm the paused state was persisted.

Usage:
    python scripts/test_redis_checkpoint_part1_pause.py
"""

from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt
from langgraph.checkpoint.redis import RedisSaver

import os
REDIS_URL = f"redis://{os.getenv('REDIS_HOST', '127.0.0.1')}:{os.getenv('REDIS_PORT', 6379)}"

#REDIS_URL = "redis://localhost:6379"
THREAD_ID = "redis-persistence-test-1"


class ToyState(TypedDict):
    value: str


def node_a(state: dict) -> dict:
    """First toy node: set ``value`` to a fixed marker.

    Parameters
    ----------
    state : dict (required)
        The toy graph state.

    Returns
    -------
    dict
        ``{"value": "from_a"}``.

    Example
    -------
    >>> node_a({"value": "start"})
    {'value': 'from_a'}
    """
    print("  [node_a] running...")
    return {"value": "from_a"}


def node_b_with_interrupt(state: dict) -> dict:
    """Second toy node: pause via ``interrupt()`` and, on resume, fold
    the human response into ``value``.

    Parameters
    ----------
    state : dict (required)
        The toy graph state.

    Returns
    -------
    dict
        On resume, ``{"value": f"{state['value']}_and_{human_input}"}``;
        while paused the node yields an interrupt.

    Example
    -------
    >>> node_b_with_interrupt({"value": "from_a"})  # resumed with "APPROVED"
    {'value': 'from_a_and_APPROVED'}
    """
    print("  [node_b] about to call interrupt() -- execution pauses HERE")
    human_input = interrupt({"question": "Do you approve?", "current_value": state["value"]})
    print(f"  [node_b] RESUMED -- human_input={human_input!r}")
    return {"value": f"{state['value']}_and_{human_input}"}


builder = StateGraph(ToyState)
builder.add_node("a", node_a)
builder.add_node("b", node_b_with_interrupt)
builder.add_edge(START, "a")
builder.add_edge("a", "b")
builder.add_edge("b", END)


if __name__ == "__main__":
    with RedisSaver.from_conn_string(REDIS_URL) as checkpointer:
        checkpointer.setup()
        graph = builder.compile(checkpointer=checkpointer)

        config = {"configurable": {"thread_id": THREAD_ID}}
        print(f"=== Invoking with thread_id={THREAD_ID!r} ===")
        result = graph.invoke({"value": "start"}, config=config)

        has_interrupt = "__interrupt__" in result
        print(f"\nDid it pause? {has_interrupt}")
        if has_interrupt:
            print(f"Interrupt payload: {result['__interrupt__']}")

        print("\n>>> This process is now exiting completely. <<<")
        print(">>> Run scripts/test_redis_checkpoint_part2_resume.py as a FRESH, SEPARATE process next. <<<")
