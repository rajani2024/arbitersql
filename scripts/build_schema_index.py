"""
Builds the Chroma schema vector index used by schema_retriever.py. It
renders each table in SCHEMA_CATALOG to a text document, embeds the
documents with the sentence-transformers model, and writes them into a
fresh ``schema_tables`` collection (dropping any existing one). This is
a one-time setup task, re-run when the schema changes.

Usage (from the project root):
    python scripts/build_schema_index.py
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TF info/warning noise
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # disable Chroma's telemetry attempt

import sys
from pathlib import Path

# This script lives in a sibling folder to app/, which holds
# schema_catalog.py; add app/ to the import path explicitly rather than
# packaging the project.
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

import chromadb
from sentence_transformers import SentenceTransformer
from schema_catalog import SCHEMA_CATALOG, render_table_document

VECTOR_STORE_DIR = "vector_store/schema_index"
COLLECTION_NAME = "schema_tables"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def main():
    """Render, embed, and index every table in ``SCHEMA_CATALOG``.

    Returns
    -------
    None
        Rebuilds the ``schema_tables`` collection under
        ``VECTOR_STORE_DIR``, replacing any existing one.

    Example
    -------
    >>> main()  # run as a script
    """
    print(f"Loading embedding model '{EMBEDDING_MODEL}' (first run downloads it, ~90MB)...")
    model = SentenceTransformer(EMBEDDING_MODEL)

    client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)
    existing = [c.name for c in client.list_collections()]
    if COLLECTION_NAME in existing:
        client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(COLLECTION_NAME)

    documents, ids, metadatas = [], [], []
    for entry in SCHEMA_CATALOG:
        doc = render_table_document(entry)
        documents.append(doc)
        ids.append(entry["table"])
        metadatas.append({"table": entry["table"]})
        print(f"  prepared: {entry['table']}")

    print("Computing embeddings...")
    embeddings = model.encode(documents).tolist()

    collection.add(ids=ids, documents=documents, embeddings=embeddings, metadatas=metadatas)
    print(f"\nIndexed {len(documents)} tables into '{VECTOR_STORE_DIR}'.")


if __name__ == "__main__":
    main()
