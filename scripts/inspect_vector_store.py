"""
Debugging utility that prints the contents of the Chroma schema-index
vector store: every collection, its item count, and each item's id,
metadata, and document text. It is an exploration tool, not part of the
application.

Usage:
    python scripts/inspect_vector_store.py
"""

import chromadb

VECTOR_STORE_DIR = "vector_store/schema_index"


def main():
    """Print every collection in the vector store and each item's id,
    metadata, and document.

    Returns
    -------
    None
        Writes to stdout only.

    Example
    -------
    >>> main()  # run as a script
    """
    client = chromadb.PersistentClient(path=VECTOR_STORE_DIR)

    collections = client.list_collections()
    print(f"Collections found in '{VECTOR_STORE_DIR}': {len(collections)}")
    for c in collections:
        print(f"  - {c.name}")

    for c in collections:
        collection = client.get_collection(c.name)
        count = collection.count()
        print(f"\nCollection '{c.name}': {count} items")

        # Pull everything back; fine at this scale, would paginate for a
        # large collection.
        data = collection.get(include=["documents", "metadatas"])
        for id_, doc, meta in zip(data["ids"], data["documents"], data["metadatas"]):
            print(f"\n  id: {id_}")
            print(f"  metadata: {meta}")
            print(f"  document:\n    " + doc.replace("\n", "\n    "))


if __name__ == "__main__":
    main()
