"""
Utility: inspect the contents of the Chroma vector store.

Not part of the application itself -- a debugging/exploration tool,
same spirit as using MySQL Workbench to browse MySQL, just for the
vector database instead.

Usage:
    python scripts/inspect_vector_store.py
"""

import chromadb

VECTOR_STORE_DIR = "vector_store/schema_index"


def main():
    client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)

    collections = client.list_collections()
    print(f"Collections found in '{VECTOR_STORE_DIR}': {len(collections)}")
    for c in collections:
        print(f"  - {c.name}")

    for c in collections:
        collection = client.get_collection(c.name)
        count = collection.count()
        print(f"\nCollection '{c.name}': {count} items")

        # Pull everything back (fine at our scale -- 5 items; would use
        # pagination/limit for a large collection).
        data = collection.get(include=["documents", "metadatas"])
        for id_, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            print(f"\n  id: {id_}")
            print(f"  metadata: {meta}")
            print(f"  document:\n    " + doc.replace("\n", "\n    "))


if __name__ == "__main__":
    main()
