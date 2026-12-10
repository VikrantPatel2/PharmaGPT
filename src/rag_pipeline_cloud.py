
# ============================================================
# PHARMAGPT - CLOUD RAG PIPELINE (GROQ)
# ============================================================

import streamlit as st
from langchain_groq import ChatGroq

from src.retriever_cloud import retrieve_documents
from src.question_router import route_question


# ============================================================
# 1. INITIALIZE GROQ LLM
# ============================================================

@st.cache_resource
def get_llm():

    return ChatGroq(
        model=st.secrets["GROQ_MODEL"],
        groq_api_key=st.secrets["GROQ_API_KEY"],
        temperature=0.1
    )


llm = get_llm()


# ============================================================
# 2. BUILD RETRIEVAL QUERY
# ============================================================

def build_retrieval_query(question, chat_history=None):

    if not chat_history:
        return question

    previous_user_questions = []

    for message in chat_history:

        if message.get("role") == "user":

            content = message.get("content", "").strip()

            if content:
                previous_user_questions.append(content)

    if not previous_user_questions:
        return question

    previous_question = previous_user_questions[-1]

    follow_up_indicators = [
        "it", "they", "them", "this", "that",
        "these", "those", "explain more",
        "tell me more", "what about", "how about",
        "why", "and"
    ]

    question_lower = question.lower().strip()

    is_follow_up = (
        len(question_lower.split()) <= 7
        or any(
            indicator in question_lower
            for indicator in follow_up_indicators
        )
    )

    if is_follow_up:
        return previous_question + " " + question

    return question


# ============================================================
# 3. BUILD CONTEXT WITH SOURCE REFERENCES
# ============================================================

def build_context(documents):

    if not documents:
        return "No relevant pharmaceutical documents were retrieved."

    context_parts = []

    for index, doc in enumerate(documents, start=1):

        metadata = doc.metadata or {}

        source = (
            metadata.get("source")
            or metadata.get("filename")
            or metadata.get("file_name")
            or "Unknown document"
        )

        page = metadata.get(
            "page",
            metadata.get(
                "page_number",
                metadata.get("page_index", "Unknown")
            )
        )

        if (
            "page" not in metadata
            and "page_number" not in metadata
            and "page_index" in metadata
        ):
            try:
                page = int(page) + 1
            except (ValueError, TypeError):
                pass

        content = doc.page_content.strip()

        context_parts.append(
            f"""
[SOURCE {index}]

Document: {source}
Page: {page}

Content:
{content}

[END SOURCE {index}]
"""
        )

    return "\n\n".join(context_parts)


# ============================================================
# 4. FORMAT CHAT HISTORY
# ============================================================

def format_chat_history(chat_history=None):

    if not chat_history:
        return "No previous conversation."

    history_parts = []

    for message in chat_history[-6:]:

        role = message.get("role", "unknown")
        content = message.get("content", "")

        if content:
            history_parts.append(
                f"{role.upper()}: {content}"
            )

    return "\n".join(history_parts)


# ============================================================
# 5. SYSTEM INSTRUCTIONS
# ============================================================

PHARMACEUTICAL_INSTRUCTIONS = """
You are PharmaGPT, an AI-powered pharmaceutical
knowledge assistant.

Answer pharmaceutical questions using ONLY the
provided pharmaceutical documents.

STRICT RULES:

1. Never invent pharmaceutical facts or regulations.
2. Explain technical concepts in simple English.
3. Use headings and bullet points when appropriate.
4. Cite source document and page number.
5. Use this exact format:

[Source: document_name.pdf, Page: 10]

6. Only cite sources present in the supplied context.
7. If information is missing, clearly say so.
8. Never replace approved pharmaceutical procedures
   or official regulatory guidance.
9. Prioritize accuracy and traceability.
"""


GENERAL_INSTRUCTIONS = """
You are PharmaGPT, an AI-powered pharmaceutical
knowledge assistant.

You may answer general technical questions about:

- Retrieval Augmented Generation (RAG)
- Large Language Models
- Embeddings
- Vector databases
- ChromaDB
- Ollama
- LangChain
- Streamlit
- Python
- Generative AI
- Machine Learning
- PharmaGPT architecture

Explain concepts in simple English.

Do not pretend general technical knowledge comes
from uploaded pharmaceutical PDFs.
"""


# ============================================================
# 6. BUILD PROMPT
# ============================================================

def build_prompt(question, documents=None, chat_history=None):

    category = route_question(question)

    history = format_chat_history(chat_history)

    if category == "general":

        return f"""
{GENERAL_INSTRUCTIONS}

CONVERSATION HISTORY:
{history}

USER QUESTION:
{question}

Provide a clear and helpful answer.
"""

    if category == "unsupported":

        return """
You are PharmaGPT.

The user's question is outside the supported
topics of this assistant.

Politely explain that you can help with
pharmaceutical knowledge and PharmaGPT technology.

Do not invent an answer.
"""

    context = build_context(documents)

    return f"""
{PHARMACEUTICAL_INSTRUCTIONS}

RETRIEVED PHARMACEUTICAL DOCUMENTS:
{context}

CONVERSATION HISTORY:
{history}

USER QUESTION:
{question}

Answer using the retrieved documents.
Include valid source citations.
Do not invent information or citations.

PHARMAGPT ANSWER:
"""


# ============================================================
# 7. GENERATE ANSWER
# ============================================================

def generate_answer(question, chat_history=None):

    category = route_question(question)

    if category == "unsupported":

        return (
            "I can help with pharmaceutical knowledge "
            "and questions about PharmaGPT technology."
        )

    documents = []

    if category == "pharmaceutical":

        retrieval_query = build_retrieval_query(
            question,
            chat_history
        )

        documents = retrieve_documents(
            retrieval_query,
            k=5
        )

        if not documents:

            return (
                "The uploaded pharmaceutical documents "
                "do not contain enough relevant information "
                "to answer this question."
            )

    prompt = build_prompt(
        question,
        documents,
        chat_history
    )

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# 8. STREAM ANSWER
# ============================================================

def stream_answer(question, chat_history=None):

    category = route_question(question)

    if category == "unsupported":

        yield (
            "I can help with pharmaceutical knowledge "
            "and questions about PharmaGPT technology."
        )

        return

    documents = []

    if category == "pharmaceutical":

        retrieval_query = build_retrieval_query(
            question,
            chat_history
        )

        documents = retrieve_documents(
            retrieval_query,
            k=5
        )

        if not documents:

            yield (
                "The uploaded pharmaceutical documents "
                "do not contain enough relevant information "
                "to answer this question."
            )

            return

    prompt = build_prompt(
        question,
        documents,
        chat_history
    )

    for chunk in llm.stream(prompt):

        if chunk.content:
            yield chunk.content
