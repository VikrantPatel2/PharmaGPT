
# PharmaGPT – AI-Powered Pharmaceutical Knowledge Assistant

PharmaGPT is a Retrieval-Augmented Generation (RAG) based
AI application designed to answer pharmaceutical knowledge
questions using uploaded PDF documents.

It combines Large Language Models, semantic search, vector
databases, and document-grounded question answering to make
pharmaceutical information easier to access and understand.

## Project Overview

PharmaGPT allows users to upload pharmaceutical documents
and ask questions about their contents.

The application retrieves relevant information from uploaded
PDFs and uses a locally running Large Language Model to
generate context-aware answers with source references.

It also supports general technical questions about RAG and
the technologies used to build the application.

## Key Features

- Upload and process pharmaceutical PDF documents.
- Extract text and split documents into chunks.
- Generate semantic embeddings.
- Store document embeddings in ChromaDB.
- Retrieve relevant document passages.
- Generate answers using Ollama and Qwen 2.5.
- Display source document names and page references.
- Route pharmaceutical and general technical questions.
- Maintain conversational chat history.
- Export conversations as PDF.
- Evaluate RAG performance using RAGAS.
- Track user feedback.
- Monitor document retrieval activity.
- Generate retrieval analytics and CSV reports.

## Technology Stack

| Category | Technology |
|---|---|
| Programming | Python |
| Frontend | Streamlit |
| LLM | Qwen 2.5 3B |
| LLM Runtime | Ollama |
| Embeddings | Nomic Embed Text |
| Framework | LangChain |
| Vector Database | ChromaDB |
| RAG Evaluation | RAGAS |
| Data Processing | Pandas |
| Reporting | ReportLab, CSV |
| Version Control | Git, GitHub |

## Architecture

1. User uploads a pharmaceutical PDF.
2. PDF ingestion extracts the document text.
3. Text is divided into smaller chunks.
4. Nomic generates vector embeddings.
5. ChromaDB stores the embeddings.
6. User submits a question.
7. Question routing identifies the question category.
8. The retriever searches for relevant document chunks.
9. Qwen 2.5 generates an answer using the retrieved context.
10. PharmaGPT presents the answer with source references.

## Project Structure

PharmaGPT/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── src/
│   ├── pdf_ingestion.py
│   ├── retriever.py
│   ├── rag_pipeline.py
│   ├── question_router.py
│   ├── document_manager.py
│   ├── report_generator.py
│   ├── retrieval_report.py
│   ├── evaluation.py
│   ├── feedback.py
│   └── document_analytics.py
│
├── reports/
│
└── tests/

## Installation

### 1. Clone the repository

git clone https://github.com/YOUR_USERNAME/PharmaGPT.git

cd PharmaGPT

### 2. Create a virtual environment

python -m venv .venv

### 3. Activate the environment (Windows)

.venv\Scripts\Activate.ps1

### 4. Install dependencies

python -m pip install -r requirements.txt

### 5. Install and start Ollama

Install Ollama from:

https://ollama.com/

Pull the required models:

ollama pull qwen2.5:3b

ollama pull nomic-embed-text

Ensure the Ollama service is running.

### 6. Run the application

streamlit run app.py

Open:

http://localhost:8501

## Evaluation

PharmaGPT includes RAG evaluation using RAGAS.

Evaluation metrics include:

- Faithfulness
- Answer Relevancy
- Context Relevance
- Answer Coverage

These metrics help assess answer grounding and retrieval
quality. They are experimental indicators, not guarantees
of pharmaceutical correctness.

## Future Improvements

- Improved semantic question classification.
- Advanced hybrid search.
- Reranking retrieved document chunks.
- Better duplicate document detection.
- Persistent conversation storage.
- Deployment with secure document management.
- Automated evaluation benchmarks.

## Important Disclaimer

PharmaGPT is an educational and technical demonstration.

It is not a substitute for approved pharmaceutical
procedures, qualified professional judgment, or official
regulatory guidance.

Always verify important pharmaceutical information
against authoritative and current source documents.

## Author

Vikrant Patel

GitHub: https://github.com/VikrantPatel2

LinkedIn: https://www.linkedin.com/in/vikrant-patel-8a5032286/
