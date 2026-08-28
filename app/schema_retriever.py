"""
Schema retriever: given a natural-language question, it returns the set
of tables likely to be needed to answer it, so that only the relevant
part of the schema is passed to the SQL generation step. It is a
pre-filter only and does not call an LLM; final table-relevance
decisions are left to the SQL Generation Agent, which must read the
candidate tables anyway while composing the query. The mechanism is
embedding similarity against a Chroma index plus foreign-key expansion,
tuned (via scripts/evaluate_schema_retrieval.py) to favor recall over
precision: extra candidate tables are harmless because the generator
ignores what it does not use, whereas a dropped table is not
recoverable. For a schema small enough to fit entirely in a prompt this
step is close to a no-op; it exists to let the system scale to schemas
too large to include in full.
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
    """Return the shared SentenceTransformer embedding model, loading it
    on first use and caching it in a module global.

    Returns
    -------
    SentenceTransformer
        The loaded ``all-MiniLM-L6-v2`` model.

    Example
    -------
    >>> _get_model().encode(["late loan payments"]).shape
    (1, 384)
    """
    global _model
    if _model is None:
        start = time.perf_counter()
        _model = SentenceTransformer(EMBEDDING_MODEL)
        print(f"  [timing] Embedding model loaded (one-time cost): {time.perf_counter() - start:.2f}s")
    return _model


def _get_collection():
    """Return the shared Chroma collection holding the table embeddings,
    connecting to the persistent store on first use and caching it.

    Returns
    -------
    chromadb.Collection
        The ``schema_tables`` collection from the on-disk vector store.

    Example
    -------
    >>> _get_collection().count()
    16
    """
    global _collection
    if _collection is None:
        start = time.perf_counter()
        client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)
        _collection = client.get_collection(COLLECTION_NAME)
        print(f"  [timing] Chroma collection connected (one-time cost): {time.perf_counter() - start:.2f}s")
    return _collection


def get_candidate_tables(question: str) -> list[dict]:
    """Rank every table in the schema index by embedding distance to the
    question, closest first.

    Parameters
    ----------
    question : str (required)
        The natural-language question to match tables against.

    Returns
    -------
    list[dict]
        One dict per table, sorted by ascending ``distance``, each with
        ``table`` (name), ``document`` (the indexed schema description)
        and ``distance`` (embedding distance to the question).

    Example
    -------
    >>> get_candidate_tables("Which employees are auditors?")[0]
    {'table': 'bank_employees', 'document': 'Table bank_employees ...', 'distance': 0.41}
    """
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
    """Select the candidate tables for a question by keeping those within
    a relative embedding-distance band of the best match, then expanding
    the set along foreign-key relationships.

    Parameters
    ----------
    question : str (required)
        The natural-language question.
    threshold : float, optional (default RELATIVE_DISTANCE_THRESHOLD)
        Multiplier on the best (smallest) distance; a table is kept when
        its distance is at most ``best_distance * threshold``. Larger
        values keep more tables.

    Returns
    -------
    list[dict]
        One dict per selected table, each with ``table`` (name) and
        ``document`` (the indexed schema description). Order follows the
        foreign-key expansion.

    Example
    -------
    >>> retrieve_relevant_tables("average loan amount for customers in California")
    [{'table': 'loans', 'document': '...'}, {'table': 'customers', 'document': '...'}]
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
