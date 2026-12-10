
# ============================================================
# PHARMAGPT - CLOUD PDF INGESTION
# ============================================================

from io import BytesIO
from pathlib import Path
import hashlib

import streamlit as st

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.retriever_cloud import load_vector_database


# ============================================================
# 1. PDF INGESTION
# ============================================================

def ingest_pdf(uploaded_file):

    try:

        print(f"\nProcessing: {uploaded_file.name}")

        # Read uploaded PDF
        pdf_bytes = uploaded_file.getvalue()

        # Generate document fingerprint
        file_hash = hashlib.sha256(pdf_bytes).hexdigest()

        reader = PdfReader(BytesIO(pdf_bytes))

        documents = []

        # Extract text page by page
        for page_index, page in enumerate(reader.pages):

            text = page.extract_text() or ""
            text = text.strip()

            if not text:
                continue

            documents.append(
                Document(
                    page_content=text,
                    metadata={
                        "source": Path(uploaded_file.name).name,
                        "page": page_index + 1,
                        "total_pages": len(reader.pages),
                        "document_id": file_hash
                    }
                )
            )

        # Check extracted content
        if not documents:

            return {
                "status": "error",
                "message": "No extractable text found in this PDF."
            }

        # Load cloud vector database
        vector_db = load_vector_database()

        # Check duplicate PDF
        existing = vector_db._collection.get(
            where={"document_id": file_hash},
            limit=1
        )

        if existing["ids"]:

            return {
                "status": "duplicate",
                "message": "This PDF has already been uploaded."
            }

        # Split pages into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        chunks = splitter.split_documents(documents)

        if not chunks:

            return {
                "status": "error",
                "message": "No document chunks were generated."
            }

        # Generate unique chunk IDs
        chunk_ids = []

        for index, chunk in enumerate(chunks):

            unique_text = (
                f"{file_hash}|"
                f"{chunk.metadata['page']}|"
                f"{index}|"
                f"{chunk.page_content}"
            )

            chunk_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            chunk_ids.append(chunk_id)

        # Add chunks in batches
        batch_size = 25

        for start in range(0, len(chunks), batch_size):

            batch = chunks[start:start + batch_size]

            ids = chunk_ids[start:start + batch_size]

            vector_db.add_documents(
                documents=batch,
                ids=ids
            )

        return {
            "status": "success",
            "filename": uploaded_file.name,
            "pages": len(reader.pages),
            "extracted_pages": len(documents),
            "chunks": len(chunks),
            "message": "PDF successfully added to PharmaGPT Cloud!"
        }

    except Exception as error:

        return {
            "status": "error",
            "message": f"PDF ingestion failed: {str(error)}"
        }
