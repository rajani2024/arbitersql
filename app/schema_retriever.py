"""
Schema retriever — given a natural-language question, returns the tables
likely needed to answer it.

This is a PRE-FILTER only, and deliberately does NOT call an LLM. Earlier
versions of this file added an LLM "judge" step to decide final relevance
-- that turned out to be redundant, once we thought it through properly:
the SQL Generation Agent (next component) already has to read whatever
candidate tables we give it and decide which ones it actually needs
while composing the query. Having a separate LLM call make that same
"which tables are relevant" judgment beforehand duplicates work for no
accuracy gain -- it's just an extra paid API call doing something the
next step does anyway, for free, in a single pass.

So the actual design is simple: embedding similarity + FK expansion,
tuned (via scripts/evaluate_schema_retrieval.py) to prioritize RECALL
(never eliminate a table the agent will need) over precision (a few
extra harmless candidate tables cost nothing, since the SQL generation
agent will naturally ignore what it doesn't need).

At schemas small enough to fit entirely in a prompt (ours included),
this pre-filter barely matters -- you could skip it and just send the
full schema every time. It starts earning its keep once a schema is too
large to include in full, which is the scale this is built to scale
toward, not a requirement of it.
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from sentence_transformers import SentenceTransformer

from schema_catalog import expand_with_related_tables
from threshold_config import get_threshold

VECTOR_STORE_DIR = "vector_store/schema_index"
COLLECTION_NAME = "schema_tables"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
RELATIVE_DISTANCE_THRESHOLD = get_threshold(
    "schema_retrieval", "relative_distance_threshold", default=1.15
)

_model = None
_collection = None


import time

def _get_model():
    global _model
    if _model is None:
        start = time.perf_counter()
        _model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"  [timing] Embedding model loaded (one-time cost): {time.perf_counter() - start:.2f}s")
    return _model


def _get_collection():
    global _collection
    if _collection is None:
        start = time.perf_counter()
        client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)
        _collection = client.get_collection(COLLECTION_NAME)
        print(f"  [timing] Chroma collection connected (one-time cost): {time.perf_counter() - start:.2f}s")
    return _collection


def get_candidate_tables(question: str) -> list[dict]:
    """Rank ALL tables by embedding similarity to the question."""
    model = _get_model()
    collection = _get_collection()

    query_embedding = model.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=collection.count())

    candidates = [
        {
            "table": results["metadatas"][0][i]["table"],
            "document": results["documents"][0][i],
            "distance": results["distances"][0][i],
        }
        for i in range(len(results["ids"][0]))
    ]
    candidates.sort(key=lambda c: c["distance"])
    return candidates


def retrieve_relevant_tables(question: str, threshold: float = RELATIVE_DISTANCE_THRESHOLD) -> list[dict]:
    """Pre-filter: embedding threshold + FK expansion. No LLM call.
    The SQL Generation Agent makes the final relevance call itself.
    """
    start = time.perf_counter()
    candidates = get_candidate_tables(question)
    doc_by_table = {c["table"]: c["document"] for c in candidates}

    best_distance = candidates[0]["distance"]
    semantic_matches = [c for c in candidates if c["distance"] <= best_distance * threshold]
    table_names = [c["table"] for c in semantic_matches]
    expanded_tables = expand_with_related_tables(table_names)
    elapsed = time.perf_counter() - start
    print(f"  [timing] Schema retrieval (embedding + FK expansion): {elapsed:.3f}s")

    return [{"table": t, "document": doc_by_table[t]} for t in expanded_tables]


if __name__ == "__main__":
    test_questions = [
        "What is the average loan amount for customers in California?",
        "Which employees are auditors?",
        "Show me late payments last month for customers with FICO below 650",
        "What is the credit score distribution of borrowers?",
    ]
    for q in test_questions:
        print(f"\nQuestion: {q}")
        result = retrieve_relevant_tables(q)
        included = {m["table"] for m in result}
        print(f"  Included: {included}")
