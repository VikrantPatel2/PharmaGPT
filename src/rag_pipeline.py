
# ============================================================
# PHARMAGPT - RAG PIPELINE
# ============================================================

from langchain_ollama import ChatOllama

from src.retriever import retrieve_documents
from src.question_router import route_question


# ============================================================
# 1. INITIALIZE OLLAMA LLM
# ============================================================

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.1
)


# ============================================================
# 2. BUILD RETRIEVAL QUERY
# ============================================================

def build_retrieval_query(question, chat_history=None):

    """
    Combines the current question with relevant conversation
    context so that follow-up questions can be retrieved.
    """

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

    # Use the most recent previous user question.
    previous_question = previous_user_questions[-1]

    follow_up_indicators = [
        "it",
        "they",
        "them",
        "this",
        "that",
        "these",
        "those",
        "explain more",
        "tell me more",
        "what about",
        "how about",
        "why",
        "and"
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

        retrieval_query = (
            previous_question + " " + question
        )

        return retrieval_query

    return question


# ============================================================
# 3. BUILD CONTEXT WITH SOURCE REFERENCES
# ============================================================

def build_context(documents):

    """
    Creates context from retrieved PDF documents.

    Each context section includes:
    - Source document
    - Page number
    - Retrieved text
    """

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

        # Convert zero-based page index when page is not provided.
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

    # Use only the most recent messages.
    recent_messages = chat_history[-6:]

    for message in recent_messages:

        role = message.get("role", "unknown")
        content = message.get("content", "")

        if content:

            history_parts.append(
                f"{role.upper()}: {content}"
            )

    return "\n".join(history_parts)


# ============================================================
# 5. PHARMACEUTICAL SYSTEM INSTRUCTIONS
# ============================================================

PHARMACEUTICAL_INSTRUCTIONS = """
You are PharmaGPT, an AI-powered pharmaceutical
knowledge assistant.

Your task is to answer pharmaceutical questions
using the provided pharmaceutical documents.

STRICT RULES:

1. Use ONLY the information available in the
   provided pharmaceutical context.

2. Do not invent pharmaceutical facts, regulations,
   procedures, numerical values, or references.

3. Explain technical concepts using simple English.

4. Organize answers using appropriate headings,
   bullet points, and numbered lists.

5. Answer the user's actual question directly.

6. Cite the source document and page number when
   presenting information from the context.

7. Use this exact citation format:

   [Source: document_name.pdf, Page: 10]

8. Only cite documents and page numbers that actually
   appear in the supplied context.

9. Do not create fake references.

10. If information is missing from the context,
    clearly explain that the uploaded documents do
    not contain sufficient information.

11. If only part of a question can be answered,
    answer the supported part and identify what
    information is missing.

12. Never treat your response as a replacement for
    approved pharmaceutical procedures or regulatory
    guidance.

Remember:
Accuracy and document traceability are more
important than producing a long answer.
"""


# ============================================================
# 6. GENERAL KNOWLEDGE INSTRUCTIONS
# ============================================================

GENERAL_INSTRUCTIONS = """
You are PharmaGPT, an AI-powered pharmaceutical
knowledge assistant.

You may answer general technical questions about:

- Retrieval Augmented Generation (RAG)
- Large Language Models (LLMs)
- Embeddings
- Vector databases
- ChromaDB
- Ollama
- LangChain
- Streamlit
- Python
- Generative AI
- Machine Learning
- The technology used to build PharmaGPT

Explain concepts in simple English.

Use examples when helpful.

Do not pretend that general technical knowledge
comes from uploaded pharmaceutical PDFs.

For medical, pharmaceutical, or regulatory questions,
use the pharmaceutical document-grounded answering
mode instead.
"""


# ============================================================
# 7. BUILD COMPLETE PROMPT
# ============================================================

def build_prompt(question, documents=None, chat_history=None):

    """
    Builds a prompt for the LLM.

    Supports:
    - Pharmaceutical questions
    - General technical questions
    - Unsupported questions
    """

    question_category = route_question(question)

    history = format_chat_history(chat_history)

    # --------------------------------------------------------
    # GENERAL QUESTION
    # --------------------------------------------------------

    if question_category == "general":

        prompt = f"""
{GENERAL_INSTRUCTIONS}

CONVERSATION HISTORY:

{history}

USER QUESTION:

{question}

Provide a clear and helpful answer.
"""

        return prompt

    # --------------------------------------------------------
    # UNSUPPORTED QUESTION
    # --------------------------------------------------------

    if question_category == "unsupported":

        return """
You are PharmaGPT.

The user's question is outside the supported
topics of this assistant.

Politely explain that you can help with
pharmaceutical knowledge and the technology
used to build PharmaGPT.

Do not invent an answer.
"""

    # --------------------------------------------------------
    # PHARMACEUTICAL QUESTION
    # --------------------------------------------------------

    context = build_context(documents)

    prompt = f"""
{PHARMACEUTICAL_INSTRUCTIONS}

==================================================
RETRIEVED PHARMACEUTICAL DOCUMENTS
==================================================

{context}

==================================================
CONVERSATION HISTORY
==================================================

{history}

==================================================
USER QUESTION
==================================================

{question}

==================================================
INSTRUCTIONS FOR YOUR RESPONSE
==================================================

Answer the user's question using the retrieved
documents.

Include source document names and page numbers
for supported information.

If the documents do not contain enough information,
say so clearly.

Do not invent information or citations.

PHARMAGPT ANSWER:
"""

    return prompt


# ============================================================
# 8. GENERATE ANSWER
# ============================================================

def generate_answer(question, chat_history=None):

    """
    Generates a complete answer without streaming.
    """

    category = route_question(question)

    if category == "unsupported":

        return (
            "I can help with pharmaceutical knowledge "
            "and questions about the technology used "
            "to build PharmaGPT."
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
                "to answer this question. Please upload "
                "a relevant document or try a more "
                "specific question."
            )

    prompt = build_prompt(
        question,
        documents,
        chat_history
    )

    response = llm.invoke(prompt)

    return response.content


# ============================================================
# 9. STREAM ANSWER
# ============================================================

def stream_answer(question, chat_history=None):

    """
    Streams the LLM response.
    """

    category = route_question(question)

    if category == "unsupported":

        yield (
            "I can help with pharmaceutical knowledge "
            "and questions about the technology used "
            "to build PharmaGPT."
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
