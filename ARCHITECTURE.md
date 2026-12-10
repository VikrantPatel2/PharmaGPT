
# PharmaGPT – System Architecture

## 1. High-Level Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Interface]

    B --> C[PDF Upload]
    C --> D[PDF Text Extraction]
    D --> E[Text Chunking]
    E --> F[Nomic Embeddings]
    F --> G[ChromaDB Vector Database]

    B --> H[User Question]
    H --> I[Question Router]

    I --> J[Pharmaceutical Question]
    I --> K[General Technical Question]

    J --> L[Semantic Retrieval]
    G --> L

    L --> M[Relevant Document Chunks]
    M --> N[Context and Prompt Builder]

    K --> O[General Knowledge Prompt]

    N --> P[Qwen 2.5 3B]
    O --> P

    P --> Q[Generated Answer]
    Q --> R[Source References]
    R --> S[Streamlit Response]
```

## 2. Main Components

### Frontend
Streamlit provides the user interface for PDF uploads,
question answering, chat history, analytics, and feedback.

### PDF Ingestion
Extracts text from uploaded PDFs and splits it into
smaller chunks.

### Embedding Model
Nomic Embed Text converts document chunks into
numerical vector representations.

### Vector Database
ChromaDB stores embeddings and supports semantic retrieval.

### Question Router
Separates pharmaceutical questions from general
technical questions.

### Retrieval Pipeline
Finds relevant passages from uploaded documents.

### Language Model
Qwen 2.5 3B generates responses using the retrieved
context for pharmaceutical questions.

### Evaluation
RAGAS evaluates answer faithfulness and relevance.

## 3. Data Flow

PDF → Extraction → Chunking → Embeddings → ChromaDB

Question → Routing → Retrieval → Context → Qwen LLM

Qwen LLM → Answer → Source References → User

## 4. Supporting Modules

- Feedback tracking
- Document usage analytics
- Retrieval evaluation
- PDF report generation
- Chat history management
