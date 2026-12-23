import os
import chromadb
from chromadb.utils import embedding_functions
from ingest import process_pdf_folder

COLLECTION_NAME = "nasa_remote_sensing"


def build_vector_store(reset: bool = True):
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_folder = os.path.join(current_dir, "data")
    db_folder = os.path.join(current_dir, "chroma_db")

    chunks = process_pdf_folder(data_folder, chunk_size=600, chunk_overlap=120)
    if not chunks:
        print(f"[!] No chunks generated from '{data_folder}'.")
        return

    client = chromadb.PersistentClient(path=db_folder)
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    if reset:
        try:
            client.delete_collection(name=COLLECTION_NAME)
            print(f"[*] Cleared existing '{COLLECTION_NAME}' collection to eliminate stale/duplicate chunks.")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    collection.upsert(
        documents=[c["text"] for c in chunks],
        ids=[c["chunk_id"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )
    print(f"[+] Rebuilt '{COLLECTION_NAME}' cleanly with {collection.count()} deduplicated chunks.")


if __name__ == "__main__":
    build_vector_store(reset=True)
