
from pathlib import Path
import chromadb

VECTOR_DB_DIR = Path(r"C:\PharmaGPT_VectorDB")
COLLECTION_NAME = "pharmagpt_documents"


def get_collection():

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    return collection


def get_document_statistics():

    collection = get_collection()

    records = collection.get(
        include=["metadatas"]
    )

    document_stats = {}

    for metadata in records["metadatas"]:

        if not metadata:
            continue

        source = metadata.get(
            "source",
            "Unknown document"
        )

        document_stats.setdefault(
            source,
            {
                "chunks": 0,
                "pages": set()
            }
        )

        document_stats[source]["chunks"] += 1

        page = metadata.get("page")

        if page is not None:
            document_stats[source]["pages"].add(page)

    results = []

    for source, stats in document_stats.items():

        results.append({
            "document": source,
            "chunks": stats["chunks"],
            "pages": len(stats["pages"]),
            "status": "Indexed"
        })

    return results


def delete_document(document_name):

    collection = get_collection()

    collection.delete(
        where={
            "source": document_name
        }
    )

    return True
