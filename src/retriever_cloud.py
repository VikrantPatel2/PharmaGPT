
# ============================================================
# PHARMAGPT - CLOUD DOCUMENT RETRIEVER
# ============================================================

from pathlib import Path
import streamlit as st

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# 1. VECTOR DATABASE CONFIGURATION
# ============================================================

VECTOR_DB_DIR = Path("cloud_vector_db")

COLLECTION_NAME = "pharmagpt_cloud_documents"


# ============================================================
# 2. LOAD CLOUD EMBEDDING MODEL
# ============================================================

@st.cache_resource
def load_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings


# ============================================================
# 3. LOAD VECTOR DATABASE
# ============================================================

@st.cache_resource
def load_vector_database():

    embeddings = load_embeddings()

    VECTOR_DB_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    vector_db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DB_DIR)
    )

    return vector_db


# ============================================================
# 4. RETRIEVE RELEVANT DOCUMENTS
# ============================================================

def retrieve_documents(question, k=5, threshold=0.65):

    vector_db = load_vector_database()

    results = vector_db.similarity_search_with_relevance_scores(
        question,
        k=k * 3
    )

    relevant_documents = []
    seen_content = set()

    print("\n========== CLOUD RETRIEVAL RESULTS ==========")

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

    print("\n========== CLOUD RETRIEVAL SUMMARY ==========")
    print(f"Retrieved: {len(results)}")
    print(f"Accepted: {len(relevant_documents)}")

    return relevant_documents
