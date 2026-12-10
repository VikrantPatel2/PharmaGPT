
import streamlit as st

from src.rag_pipeline_cloud import (
    stream_answer,
    build_retrieval_query
)
from src.retriever_cloud import load_vector_database
from src.pdf_ingestion_cloud import ingest_pdf
from src.question_router import route_question


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PharmaGPT Cloud",
    page_icon="💊",
    layout="wide"
)


# =====================================================
# SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_documents" not in st.session_state:
    st.session_state.uploaded_documents = set()


# =====================================================
# HEADER
# =====================================================

st.title("💊 PharmaGPT Cloud")

st.markdown(
    """
    Your AI-powered pharmaceutical knowledge assistant.

    Ask pharmaceutical questions using uploaded PDFs
    or explore general AI and RAG concepts.
    """
)

st.info(
    "Pharmaceutical answers are grounded in retrieved "
    "documents. Always verify important decisions "
    "against approved procedures and regulatory guidance."
)


# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.header("📤 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose pharmaceutical PDF files",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        "Process Documents",
        disabled=not uploaded_files,
        use_container_width=True
    ):

        for uploaded_file in uploaded_files:

            with st.spinner(
                f"Processing {uploaded_file.name}..."
            ):

                result = ingest_pdf(uploaded_file)

            if result["status"] == "success":

                st.success(result["message"])

                st.write(
                    "Pages extracted:",
                    result["extracted_pages"]
                )

                st.write(
                    "Chunks stored:",
                    result["chunks"]
                )

                st.session_state.uploaded_documents.add(
                    uploaded_file.name
                )

            elif result["status"] == "duplicate":

                st.warning(result["message"])

            else:

                st.error(result["message"])

    st.divider()

    st.subheader("⚙️ Technology")

    st.write("• Groq LLM")
    st.write("• Hugging Face Embeddings")
    st.write("• ChromaDB")
    st.write("• LangChain")
    st.write("• Streamlit")

    st.divider()

    st.metric(
        "Documents uploaded this session",
        len(st.session_state.uploaded_documents)
    )

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.rerun()


# =====================================================
# CHAT HISTORY
# =====================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View source references"):

                for source in message["sources"]:
                    st.write(
                        f"📄 {source['source']} | "
                        f"Page {source['page']}"
                    )


# =====================================================
# CHAT INPUT
# =====================================================

question = st.chat_input(
    "Ask PharmaGPT a question..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        category = route_question(question)

        answer = ""
        sources = []

        if category == "unsupported":

            answer = (
                "I can help with pharmaceutical knowledge "
                "and questions about PharmaGPT technology."
            )

            st.markdown(answer)

        else:

            documents = []

            if category == "pharmaceutical":

                try:

                    retrieval_query = build_retrieval_query(
                        question,
                        st.session_state.messages[:-1]
                    )

                    with st.spinner(
                        "Searching pharmaceutical documents..."
                    ):

                        vector_db = load_vector_database()

                        documents = vector_db.similarity_search(
                            retrieval_query,
                            k=5
                        )

                    if not documents:

                        answer = (
                            "No relevant documents were found. "
                            "Please upload a relevant pharmaceutical PDF."
                        )

                        st.warning(answer)

                except Exception as error:

                    st.error(
                        f"Document retrieval failed: {error}"
                    )

                    answer = "Unable to retrieve documents."

            if category == "general" or documents:

                try:

                    with st.spinner(
                        "Generating answer with Groq..."
                    ):

                        response = st.write_stream(
                            stream_answer(
                                question,
                                st.session_state.messages[:-1]
                            )
                        )

                    answer = response

                    if category == "pharmaceutical":

                        seen = set()

                        for doc in documents:

                            metadata = doc.metadata or {}

                            source = metadata.get(
                                "source",
                                "Unknown document"
                            )

                            page = metadata.get(
                                "page",
                                "Unknown"
                            )

                            key = (source, page)

                            if key not in seen:

                                seen.add(key)

                                sources.append({
                                    "source": source,
                                    "page": page
                                })

                        if sources:

                            with st.expander(
                                "View source references",
                                expanded=True
                            ):

                                for source in sources:

                                    st.write(
                                        f"📄 {source['source']} "
                                        f"| Page {source['page']}"
                                    )

                except Exception as error:

                    st.error(
                        f"Answer generation failed: {error}"
                    )

                    answer = (
                        "Unable to generate an answer. "
                        "Please check the cloud configuration."
                    )

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources
        })


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "PharmaGPT Cloud | Educational and research purposes only."
)
