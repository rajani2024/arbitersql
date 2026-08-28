"""
Day 3 — Build the schema vector index.

Lives in scripts/, not app/, because this is a one-time (or
re-run-on-schema-change) setup task -- not something the running
application calls itself. Same category as load_data.py.

Usage (from the project root):
    python scripts/build_schema_index.py
"""

import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TF info/warning noise (oneDNN notice etc.)
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # hide Chroma's broken telemetry attempt

import sys
from pathlib import Path

# app/ holds the actual application code (schema_catalog.py). This script
# lives in a sibling folder, so we add app/ to the import path explicitly
# rather than restructuring into a formal installed package -- simplest
# thing that works for a project this size.
sys.path.insert(0, str(Path(__file__).parent.parent / "app"))

import chromadb
from sentence_transformers import SentenceTransformer
from schema_catalog import SCHEMA_CATALOG, render_table_document

VECTOR_STORE_DIR = "vector_store/schema_index"
COLLECTION_NAME = "schema_tables"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def main():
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
