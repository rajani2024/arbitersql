"""
Part 2 of 2 -- run this as a COMPLETELY SEPARATE process, after part 1
has already exited. This process has no shared memory with part 1 at
all -- if this correctly resumes using only the thread_id, that's real
proof the pause survived a genuine process boundary, not just resuming
within one continuous script.

Usage (after running part1 first, and letting it fully exit):
    python scripts/test_redis_checkpoint_part2_resume.py
"""

from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.redis import RedisSaver

REDIS_URL = "redis://localhost:6379"
THREAD_ID = "redis-persistence-test-1"


class ToyState(TypedDict):
    value: str


def node_a(state: dict) -> dict:
    print("  [node_a] running...")
    return {"value": "from_a"}


def node_b_with_interrupt(state: dict) -> dict:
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
