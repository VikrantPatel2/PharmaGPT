
from pathlib import Path
import streamlit as st

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings


# ==========================================
# VECTOR DATABASE CONFIGURATION
# ==========================================

VECTOR_DB_DIR = Path(r"C:\PharmaGPT_VectorDB")

COLLECTION_NAME = "pharmagpt_documents"


# ==========================================
# LOAD VECTOR DATABASE
# ==========================================

@st.cache_resource
def load_vector_database():

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    vector_db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_DIR)
    )

    return vector_db


# ==========================================
# RETRIEVE RELEVANT DOCUMENTS
# ==========================================


def retrieve_documents(question, k=5, threshold=0.65):

    vector_db = load_vector_database()

    # Retrieve additional results to allow duplicate removal
    results = vector_db.similarity_search_with_relevance_scores(
        question,
        k=k * 3
    )

    relevant_documents = []
    seen_content = set()

    print("\n========== RETRIEVAL RESULTS ==========")

    for index, (doc, score) in enumerate(results, start=1):

        source = doc.metadata.get("source", "Unknown")
        page = doc.metadata.get("page", "Unknown")

        print(f"\nResult {index}")
        print(f"Source: {source}")
        print(f"Page: {page}")
        print(f"Relevance Score: {score:.4f}")

        if score < threshold:
            print("Status: FILTERED - LOW RELEVANCE")
            continue

        # Normalize text to identify duplicate chunks
        normalized_content = " ".join(
            doc.page_content.lower().split()
        )

        if normalized_content in seen_content:
            print("Status: FILTERED - DUPLICATE")
            continue

        seen_content.add(normalized_content)
        relevant_documents.append(doc)

        print("Status: ACCEPTED")

        if len(relevant_documents) >= k:
            break

    print("\n========== RETRIEVAL SUMMARY ==========")
    print(f"Retrieved: {len(results)}")
    print(f"Accepted after filtering: {len(relevant_documents)}")

    return relevant_documents

