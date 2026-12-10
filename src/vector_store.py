
from pathlib import Path
import chromadb

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from document_loader import load_pdf_documents
from text_splitter import split_documents


PROJECT_DIR = Path(__file__).resolve().parents[1]
VECTOR_DB_DIR = Path(r"C:\PharmaGPT_VectorDB")

COLLECTION_NAME = "pharmagpt_documents"
BATCH_SIZE = 25


def create_vector_database():

    print("\nLoading pharmaceutical PDFs...")
    documents = load_pdf_documents()

    print("\nSplitting documents...")
    chunks = split_documents(documents)

    print(f"\nTotal chunks: {len(chunks)}")

    print("\nLoading Nomic embedding model...")
    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    print("\nConnecting to ChromaDB...")

    # Create the persistent ChromaDB client
    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    # Delete the old collection before rebuilding it
    try:
        client.delete_collection(
            name=COLLECTION_NAME
        )
        print("Previous collection deleted.")
    except Exception:
        print("No previous collection found.")

    # Create a fresh collection
    vector_db = Chroma(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings
    )

    print("\nStarting batch-wise embedding and storage...")

    total_chunks = len(chunks)

    for start in range(0, total_chunks, BATCH_SIZE):

        batch = chunks[start:start + BATCH_SIZE]

        ids = [
            f"chunk_{i:06d}"
            for i in range(start, start + len(batch))
        ]

        vector_db.add_documents(
            documents=batch,
            ids=ids
        )

        completed = min(start + BATCH_SIZE, total_chunks)

        print(
            f"Stored {completed}/{total_chunks} chunks"
        )

    print("\n========== DATABASE SUMMARY ==========")

    print(
        "Stored chunks:",
        vector_db._collection.count()
    )

    print("Database location:", VECTOR_DB_DIR)

    print("\nVector database created successfully!")

    return vector_db


if __name__ == "__main__":

    create_vector_database()
