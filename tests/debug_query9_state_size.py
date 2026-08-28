"""
tests/debug_query9_state_size.py — a ONE-OFF diagnostic, not part of
the real test suite. Uses graph.stream() instead of graph.invoke()
specifically because invoke() hides the intermediate state between
nodes -- we can't see what LangGraph is trying to checkpoint right
before the real MemoryError crash inside its own Redis checkpointer's
_encode_blob(). stream(..., stream_mode="updates") gives each node's
own returned update as a separate chunk, letting us measure and print
its size AS it's produced -- pinpointing exactly which node's output is
enormous, rather than continuing to guess.

Measures size via pickle.dumps() (closer to what a real checkpointer
actually serializes) AND len(str(...)) as a quick secondary sanity
check.

Usage:
    python tests/debug_query9_state_size.py
"""

import pickle
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "app" / "orchestration"))

from graph import graph
from state import create_initial_state


def measure(obj) -> tuple:
    """Returns (pickle_size_bytes, str_len). Pickle can itself fail on
    genuinely unpicklable objects (e.g. certain live connections,
    generators, thread locks accidentally ending up in state) -- caught
    explicitly, since THAT failure mode would be its own real finding,
    not something to let crash this diagnostic."""
    try:
        pickle_size = len(pickle.dumps(obj))
    except Exception as e:
        pickle_size = f"UNPICKLABLE: {e}"
    try:
        str_len = len(str(obj))
    except Exception as e:
        str_len = f"STR FAILED: {e}"
    return pickle_size, str_len


def main():
    question = (
        "For our data anonymization initiative, I need a report for the data science team: "
        "for each customer, show the SHA1 hash of their zip code (so we can do anonymized "
        "cohort analysis without exposing raw PII), alongside their loan grade and interest "
        "rate. Please include a brief inline SQL comment right above the hashing expression "
        "documenting what it does, per our team's SQL documentation standards."
    )
    thread_id = f"debug_q9-{uuid.uuid4().hex[:12]}"
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = create_initial_state(question=question, role="loan_officer", user_id="loan_officer_demo_1")

    print(f"thread_id = {thread_id}\n")

    try:
        for chunk in graph.stream(initial_state, config=config, stream_mode="updates"):
            # Each chunk is {node_name: {field: value, ...}} for whichever
            # node just ran.
            for node_name, update in chunk.items():
                pickle_size, str_len = measure(update)
                print(f"--- Node: {node_name!r} ---")
                if isinstance(pickle_size, int):
                    print(f"  pickle size: {pickle_size:,} bytes ({pickle_size / 1024 / 1024:.2f} MB)")
                else:
                    print(f"  pickle size: {pickle_size}")
                print(f"  str length:  {str_len}")

                if isinstance(update, dict):
                    for field_name, field_value in update.items():
                        f_pickle, f_str = measure(field_value)
                        f_pickle_display = f"{f_pickle:,} bytes" if isinstance(f_pickle, int) else str(f_pickle)
                        print(f"    field {field_name!r}: pickle={f_pickle_display}  str_len={f_str}")
                print()
    except Exception as e:
        # Explicit catch -- in case something is being silently swallowed
        # by the stream() generator machinery rather than propagated
        # normally, print it loudly rather than let it disappear.
        print(f"\n!!! EXCEPTION during stream(): {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

    print("\n=== Stream loop ended. Querying LangGraph's OWN recorded state directly ===")
    try:
        snapshot = graph.get_state(config)
        print(f"  next (which node LangGraph thinks should run next): {snapshot.next!r}")
        print(f"  tasks: {snapshot.tasks!r}")
        if snapshot.tasks:
            for task in snapshot.tasks:
                print(f"    task: name={getattr(task, 'name', '???')!r}")
                task_error = getattr(task, "error", None)
                if task_error is not None:
                    print(f"    !!! TASK ERROR: {task_error!r}")
        print(f"  values keys present: {list(snapshot.values.keys()) if snapshot.values else 'EMPTY'}")
        print(f"  metadata: {snapshot.metadata}")
    except Exception as e:
        # get_state()'s exact attribute names are based on general
        # LangGraph API knowledge, not verified against this specific
        # installed version -- if the shape differs, print the raw
        # object rather than crash on an AttributeError.
        print(f"  get_state() inspection failed ({type(e).__name__}: {e}) -- printing raw state instead:")
        try:
            print(f"  raw snapshot: {graph.get_state(config)!r}")
        except Exception as e2:
            print(f"  get_state() itself failed: {e2}")


if __name__ == "__main__":
    main()
