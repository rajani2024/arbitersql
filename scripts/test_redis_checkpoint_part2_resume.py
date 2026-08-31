"""
Part 2 of 2: run as a completely separate process after part 1 has
exited. It rebuilds the same two-node graph, reconnects to Redis, finds
the paused state by thread id alone, resumes it with a simulated human
decision, and asserts the state continued from the interrupt point --
proving the pause survived a real process boundary.

Usage (after running part 1 and letting it fully exit):
    python scripts/test_redis_checkpoint_part2_resume.py
"""

from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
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
    >>> node_b_with_interrupt({"value": "from_a"})  # resumed with "APPROVED_FROM_FRESH_PROCESS"
    {'value': 'from_a_and_APPROVED_FROM_FRESH_PROCESS'}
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
        graph = builder.compile(checkpointer=checkpointer)

        config = {"configurable": {"thread_id": THREAD_ID}}

        state_snapshot = graph.get_state(config)
        print(f"Found paused state from a DIFFERENT process: pending node(s) = {state_snapshot.next}")
        print("(this alone is real proof of persistence -- this process never ran part1's invoke())")

        print("\n=== Resuming with a simulated human decision ===")
        result = graph.invoke(
            Command(resume="APPROVED_FROM_FRESH_PROCESS"),
            config=config,
        )
        print(f"Final result: {result}")

        assert result["value"] == "from_a_and_APPROVED_FROM_FRESH_PROCESS"
        print("\nCONFIRMED: a completely separate process found the paused execution")
        print("via Redis alone, and correctly resumed it from exactly where it paused.")
