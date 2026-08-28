"""
Isolated proof that LangGraph's ``interrupt()`` / ``Command(resume=...)``
mechanism genuinely pauses and resumes execution. It builds a minimal
two-node graph with no business logic, invokes it once (expecting a
pause inside the second node), then resumes with a simulated human
response and asserts the state continues from exactly the interrupt
point.

Usage:
    python scripts/test_interrupt_mechanism.py
"""

from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import MemorySaver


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
        while paused the node yields an interrupt rather than returning.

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

checkpointer = MemorySaver()
graph = builder.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    thread_id = "toy-thread-1"
    config = {"configurable": {"thread_id": thread_id}}

    print("=== Step 1: first invoke -- should run node_a, then PAUSE inside node_b ===")
    result1 = graph.invoke({"value": "start"}, config=config)
    print(f"invoke() returned: {result1}")

    has_interrupt = "__interrupt__" in result1
    print(f"\nDid it pause? ('__interrupt__' present): {has_interrupt}")
    if has_interrupt:
        print(f"Interrupt payload (what we'd show a human reviewer): {result1['__interrupt__']}")

    state_snapshot = graph.get_state(config)
    print(f"Pending node(s) (state_snapshot.next): {state_snapshot.next}")
    print("(non-empty here means genuinely paused, not finished)")

    print("\n=== Step 2: simulating time passing -- a human now responds ===")
    result2 = graph.invoke(Command(resume="APPROVED"), config=config)
    print(f"invoke() after resume returned: {result2}")

    state_snapshot_final = graph.get_state(config)
    print(f"\nPending node(s) now: {state_snapshot_final.next}")
    print("(should be EMPTY now -- the graph actually finished)")

    assert result2["value"] == "from_a_and_APPROVED", "Resume did not correctly continue from the interrupt point"
    print("\nCONFIRMED: execution genuinely paused after node_a, inside node_b,")
    print("and correctly resumed from exactly that point with the human's response.")
