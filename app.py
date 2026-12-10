
import streamlit as st
import csv
import io
import html
from src.document_analytics import (
    record_document_usage,
    get_document_usage,
    get_total_retrievals
)
from src.document_manager import (
    get_document_statistics,
    delete_document
)

from src.rag_pipeline import (
    build_prompt,
    build_retrieval_query,
    llm
)

from src.question_router import route_question
from src.retriever import retrieve_documents, load_vector_database
from src.pdf_ingestion import ingest_pdf
from src.report_generator import generate_chat_pdf
from src.evaluation import evaluate_rag
from src.retrieval_report import generate_retrieval_report
from src.feedback import save_feedback, get_feedback_summary


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="PharmaGPT | Pharmaceutical AI",
    page_icon="💊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.hero {
    padding: 28px;
    border-radius: 15px;
    background: linear-gradient(120deg, #102a43, #176b87);
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 38px;
    color: white;
    margin-bottom: 8px;
}

.hero p {
    color: #e0f2fe;
    font-size: 16px;
}

.source-box {
    background-color: #eef6ff;
    padding: 14px;
    border-left: 4px solid #176b87;
    border-radius: 5px;
    margin-top: 10px;
    margin-bottom: 10px;
    color: #102a43;
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. SESSION STATE
# =====================================================

if "messages" not in st.session_state:
    st.session_state.messages = []

if "evaluation_scores" not in st.session_state:
    st.session_state.evaluation_scores = []

if "uploaded_documents" not in st.session_state:
    st.session_state.uploaded_documents = set()

if "retrieval_report_data" not in st.session_state:
    st.session_state.retrieval_report_data = None

if "feedback_submitted" not in st.session_state:
    st.session_state.feedback_submitted = set()


# =====================================================
# 4. SOURCE EXTRACTION
# =====================================================

def extract_sources(documents):

    sources = []
    seen_sources = set()

    for doc in documents:

        metadata = doc.metadata or {}

        source = (
            metadata.get("source")
            or metadata.get("filename")
            or metadata.get("file_name")
            or "Unknown document"
        )

        page = metadata.get(
            "page",
            metadata.get("page_number", "Not available")
        )

        source_key = (str(source), str(page))

        if source_key not in seen_sources:

            seen_sources.add(source_key)

            sources.append({
                "source": str(source),
                "page": str(page)
            })

    return sources


# =====================================================
# 5. SOURCE DISPLAY
# =====================================================

def display_sources(sources):

    if not sources:
        st.warning("No source references were found.")
        return

    with st.expander("📚 View Source References", expanded=True):

        for index, source in enumerate(sources, start=1):

            safe_source = html.escape(source["source"])
            safe_page = html.escape(source["page"])

            st.markdown(
                f"""
                <div class="source-box">
                    <b>Reference {index}</b>
                    <br><br>
                    <b>📄 Document:</b> {safe_source}
                    <br>
                    <b>📖 Page:</b> {safe_page}
                </div>
                """,
                unsafe_allow_html=True
            )


# =====================================================
# 6. USER FEEDBACK DISPLAY
# =====================================================

def display_feedback(message, message_index):

    if message["role"] != "assistant":
        return

    # Find the nearest preceding user question.
    question = ""

    for previous_message in reversed(
        st.session_state.messages[:message_index]
    ):
        if previous_message["role"] == "user":
            question = previous_message["content"]
            break

    if not question:
        return

    feedback_key = f"feedback_{message_index}"

    if feedback_key in st.session_state.feedback_submitted:
        st.caption("✓ Feedback submitted.")
        return

    st.markdown("**Was this answer helpful?**")

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "👍 Helpful",
            key=f"helpful_{message_index}",
            width="stretch"
        ):

            save_feedback(
                question=question,
                answer=message["content"],
                rating="Helpful"
            )

            st.session_state.feedback_submitted.add(
                feedback_key
            )

            st.success("Thank you for your feedback!")
            st.rerun()

    with col2:

        if st.button(
            "👎 Not Helpful",
            key=f"not_helpful_{message_index}",
            width="stretch"
        ):

            save_feedback(
                question=question,
                answer=message["content"],
                rating="Not Helpful"
            )

            st.session_state.feedback_submitted.add(
                feedback_key
            )

            st.info("Thank you for helping improve PharmaGPT.")
            st.rerun()


# =====================================================
# 7. SIDEBAR
# =====================================================

with st.sidebar:

    st.title("💊 PharmaGPT")

    st.caption(
        "AI-Powered Pharmaceutical Knowledge Assistant"
    )

    st.divider()

    # PDF UPLOAD

    st.subheader("📤 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose pharmaceutical PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key="pharma_pdf_uploader"
    )

    if uploaded_files:

        st.success(
            f"{len(uploaded_files)} PDF(s) selected."
        )

    if st.button(
        "🚀 Process Documents",
        width="stretch",
        disabled=not uploaded_files
    ):

        for uploaded_file in uploaded_files:

            with st.spinner(
                f"Processing {uploaded_file.name}..."
            ):

                try:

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

                        st.session_state.uploaded_documents.add(
                            uploaded_file.name
                        )

                    else:

                        st.error(result["message"])

                except Exception as error:

                    st.error(
                        f"PDF processing failed: {error}"
                    )

    st.divider()

    # KNOWLEDGE BASE

    st.subheader("📚 Knowledge Base")

    st.write("• Pharmaceutical Manufacturing")
    st.write("• FDA Process Validation")
    st.write("• Quality Assurance")
    st.write("• WHO GMP Guidelines")
    st.write("• Uploaded pharmaceutical PDFs")

    st.divider()

    # TECHNOLOGY

    st.subheader("⚙️ Technology")

    st.write("🧠 Qwen 2.5 3B")
    st.write("🔢 Nomic Embeddings")
    st.write("🗄️ ChromaDB")
    st.write("🔗 LangChain")
    st.write("📊 RAGAS")
    st.write("🐍 Python")
    st.write("🎈 Streamlit")

    st.divider()

    # PDF EXPORT

    st.subheader("📄 Export Conversation")

    if st.session_state.messages:

        pdf_report = generate_chat_pdf(
            st.session_state.messages
        )

        st.download_button(
            label="📥 Download Chat as PDF",
            data=pdf_report,
            file_name="PharmaGPT_Chat_Report.pdf",
            mime="application/pdf",
            width="stretch"
        )

    else:

        st.caption(
            "Start a conversation to enable PDF export."
        )

    st.divider()

    # CLEAR CHAT

    if st.button(
        "🗑️ Clear Chat",
        width="stretch"
    ):

        st.session_state.messages = []
        st.session_state.evaluation_scores = []
        st.session_state.feedback_submitted = set()

        st.rerun()

    st.caption(
        "Educational document assistant. "
        "Verify pharmaceutical decisions against "
        "approved procedures and current regulations."
    )


# =====================================================
# 8. MAIN HEADER
# =====================================================

st.markdown("""
<div class="hero">

<h1>💊 PharmaGPT</h1>

<p>
Your AI-powered pharmaceutical knowledge assistant.
</p>

<p>
Explore pharmaceutical quality assurance, GMP,
process validation and manufacturing.
</p>

</div>
""", unsafe_allow_html=True)

st.info(
    "Ask general AI questions or questions about your "
    "uploaded pharmaceutical documents."
)


# =====================================================
# 9. DOCUMENT MANAGEMENT
# =====================================================

st.subheader("📁 Document Management")

try:

    document_stats = get_document_statistics()

    if document_stats:

        total_documents = len(document_stats)

        total_chunks = sum(
            item["chunks"] for item in document_stats
        )

        total_pages = sum(
            item["pages"] for item in document_stats
        )

        col1, col2, col3 = st.columns(3)

        col1.metric("Indexed Documents", total_documents)
        col2.metric("Total Pages", total_pages)
        col3.metric("Total Chunks", total_chunks)

        st.markdown("### 📚 Indexed Document Details")

        st.dataframe(
            document_stats,
            width="stretch",
            hide_index=True
        )

        st.markdown("### 🗑️ Delete a Document")

        st.warning(
            "Deleting a document removes its indexed chunks "
            "from ChromaDB, not the original PDF."
        )

        document_names = [
            item["document"] for item in document_stats
        ]

        selected_document = st.selectbox(
            "Select a document",
            options=document_names,
            key="delete_document_select"
        )

        confirm_delete = st.checkbox(
            "I confirm that I want to delete this document.",
            key="confirm_document_delete"
        )

        if st.button(
            "🗑️ Delete Selected Document",
            disabled=not confirm_delete,
            width="stretch"
        ):

            try:

                delete_document(selected_document)

                load_vector_database.clear()

                st.success(
                    f"{selected_document} removed successfully."
                )

                st.rerun()

            except Exception as error:

                st.error(
                    f"Unable to delete document: {error}"
                )

    else:

        st.info(
            "No indexed documents found. Upload a PDF to begin."
        )

except Exception as error:

    st.error(
        f"Unable to load document management: {error}"
    )

st.divider()


# =====================================================
# 10. PERFORMANCE DASHBOARD
# =====================================================

st.subheader("📊 PharmaGPT Performance Dashboard")

total_questions = sum(
    1 for message in st.session_state.messages
    if message["role"] == "user"
)

col1, col2, col3 = st.columns(3)

col1.metric("Questions Asked", total_questions)

col2.metric(
    "Documents Uploaded",
    len(st.session_state.uploaded_documents)
)

col3.metric(
    "Evaluations Completed",
    len(st.session_state.evaluation_scores)
)


# RAG EVALUATION METRICS

st.markdown("### 🧠 RAG Evaluation Metrics")

if st.session_state.evaluation_scores:

    metrics = [
        ("context_relevance", "Context Relevance"),
        ("answer_coverage", "Answer Coverage"),
        ("ragas_faithfulness", "RAGAS Faithfulness"),
        ("answer_relevancy", "Answer Relevancy")
    ]

    score_columns = st.columns(4)

    for column, (metric, label) in zip(
        score_columns, metrics
    ):

        valid_scores = [
            score.get(metric)
            for score in st.session_state.evaluation_scores
            if score.get(metric) is not None
        ]

        if valid_scores:

            average = sum(valid_scores) / len(valid_scores)

            column.metric(
                label,
                f"{average:.2f}%"
            )

        else:

            column.metric(label, "N/A")

else:

    st.caption(
        "Evaluation metrics will appear after pharmaceutical questions."
    )


st.divider()


# RETRIEVAL EVALUATION

st.markdown("### 🔍 Retrieval Performance")

if st.button(
    "🚀 Run Retrieval Evaluation",
    width="stretch"
):

    try:

        with st.spinner("Evaluating document retrieval..."):

            st.session_state.retrieval_report_data = (
                generate_retrieval_report()
            )

        st.success("Retrieval evaluation completed!")

    except Exception as error:

        st.error(
            f"Retrieval evaluation failed: {error}"
        )


if st.session_state.retrieval_report_data:

    report_data = st.session_state.retrieval_report_data

    total_test_questions = len(report_data)

    average_relevance = (
        sum(item["average_relevance"] for item in report_data)
        / total_test_questions
        if total_test_questions else 0
    )

    total_retrieved = sum(
        item["retrieved_chunks"] for item in report_data
    )

    total_accepted = sum(
        item["accepted_chunks"] for item in report_data
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Test Questions",
        total_test_questions
    )

    col2.metric(
        "Average Relevance",
        f"{average_relevance * 100:.2f}%"
    )

    col3.metric(
        "Retrieved Chunks",
        total_retrieved
    )

    col4.metric(
        "Accepted Chunks",
        total_accepted
    )

    st.markdown("#### Detailed Retrieval Results")

    st.dataframe(
        report_data,
        width="stretch",
        hide_index=True
    )

    csv_buffer = io.StringIO()

    writer = csv.DictWriter(
        csv_buffer,
        fieldnames=list(report_data[0].keys())
    )

    writer.writeheader()
    writer.writerows(report_data)

    st.download_button(
        "📥 Download Retrieval Report CSV",
        data=csv_buffer.getvalue(),
        file_name="PharmaGPT_Retrieval_Report.csv",
        mime="text/csv",
        width="stretch"
    )


st.divider()


# USER SATISFACTION DASHBOARD

st.markdown("### ⭐ User Satisfaction")

try:

    feedback_summary = get_feedback_summary()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Feedback",
        feedback_summary["total_feedback"]
    )

    col2.metric(
        "Helpful",
        feedback_summary["helpful"]
    )

    col3.metric(
        "Not Helpful",
        feedback_summary["not_helpful"]
    )

    col4.metric(
        "Satisfaction Rate",
        f'{feedback_summary["satisfaction_rate"]}%'
    )

except Exception as error:

    st.warning(
        f"Unable to load feedback metrics: {error}"
    )


st.divider()


# =====================================================
# DOCUMENT USAGE ANALYTICS
# =====================================================

st.divider()

st.markdown("### 📚 Document Usage Analytics")

try:

    usage_data = get_document_usage()

    total_retrievals = get_total_retrievals()

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Document Retrievals",
        total_retrievals
    )

    col2.metric(
        "Documents Used",
        len(usage_data)
    )

    if usage_data:

        st.markdown("#### Most Frequently Retrieved Documents")

        st.bar_chart(
            usage_data,
            x="document",
            y="retrieval_count",
            horizontal=True
        )

        st.dataframe(
            usage_data,
            width="stretch",
            hide_index=True
        )

        # DOWNLOAD ANALYTICS

        import pandas as pd

        analytics_df = pd.DataFrame(usage_data)

        st.download_button(
            label="📥 Download Document Analytics CSV",
            data=analytics_df.to_csv(index=False),
            file_name="PharmaGPT_Document_Analytics.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "No document usage recorded yet. "
            "Ask pharmaceutical questions to generate analytics."
        )

except Exception as error:

    st.error(
        f"Unable to load document analytics: {error}"
    )


# =====================================================
# 11. SAMPLE QUESTIONS
# =====================================================

with st.expander("💡 Sample Questions"):

    st.markdown("""
    **General AI questions**

    - What is RAG?
    - What is an embedding?
    - How does PharmaGPT work?

    **Pharmaceutical questions**

    - What is pharmaceutical process validation?
    - Explain the principles of WHO GMP.
    - What is the difference between QA and QC?
    - What is CAPA?

    **Unsupported questions**

    - What is the capital of Japan?
    """)


# =====================================================
# 12. DISPLAY CHAT HISTORY
# =====================================================

st.subheader("💬 PharmaGPT Chat")

for index, message in enumerate(st.session_state.messages):

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            display_sources(
                message.get("sources", [])
            )

            if message.get("evaluation"):

                with st.expander("📊 Answer Quality Evaluation"):

                    evaluation = message["evaluation"]

                    st.write(
                        "Context Relevance:",
                        evaluation.get("context_relevance", "N/A")
                    )

                    st.write(
                        "Answer Coverage:",
                        evaluation.get("answer_coverage", "N/A")
                    )

                    st.write(
                        "RAGAS Faithfulness:",
                        evaluation.get("ragas_faithfulness", "N/A")
                    )

                    st.write(
                        "Answer Relevancy:",
                        evaluation.get("answer_relevancy", "N/A")
                    )

            display_feedback(message, index)


# =====================================================
# 13. CHAT INPUT AND QUESTION ROUTING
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

    chat_history = st.session_state.messages[:-1]

    with st.chat_message("assistant"):

        answer = ""
        sources = []
        scores = None

        try:

            # QUESTION ROUTING

            question_route = route_question(question)

            st.caption(
                f"Question category: {question_route.title()}"
            )

            # UNSUPPORTED QUESTION

            if question_route == "unsupported":

                answer = (
                    "I can help with pharmaceutical knowledge "
                    "and questions about the technology behind "
                    "PharmaGPT. This question appears outside "
                    "those topics. Please ask a relevant question."
                )

                st.warning(answer)

            # GENERAL AI QUESTION

            elif question_route == "general":

                with st.spinner("Generating response..."):

                    prompt = build_prompt(
                        question,
                        [],
                        chat_history
                    )

                    answer = st.write_stream(
                        chunk.content
                        for chunk in llm.stream(prompt)
                        if chunk.content
                    )

            # PHARMACEUTICAL RAG QUESTION

            elif question_route == "pharmaceutical":

                with st.spinner(
                    "🔍 Searching pharmaceutical documents..."
                ):

                    retrieval_query = build_retrieval_query(
                        question,
                        chat_history
                    )

                    documents = retrieve_documents(
                        retrieval_query,
                        k=3
                    )
                    if documents:
                        record_document_usage(
                            question,
                            documents
                        )

                if not documents:

                    answer = (
                        "The uploaded pharmaceutical documents "
                        "do not contain enough relevant information "
                        "to answer this question. Please upload a "
                        "relevant document or try a more specific question."
                    )

                    st.warning(answer)

                else:

                    prompt = build_prompt(
                        question,
                        documents,
                        chat_history
                    )

                    with st.spinner("Generating answer..."):

                        answer = st.write_stream(
                            chunk.content
                            for chunk in llm.stream(prompt)
                            if chunk.content
                        )

                    sources = extract_sources(documents)

                    # RAG EVALUATION

                    with st.spinner("Evaluating answer quality..."):

                        scores = evaluate_rag(
                            question,
                            answer,
                            documents
                        )

                    st.session_state.evaluation_scores.append(
                        scores
                    )

                    with st.expander(
                        "📊 Answer Quality Evaluation",
                        expanded=False
                    ):

                        col1, col2 = st.columns(2)

                        col1.metric(
                            "Context Relevance",
                            f'{scores.get("context_relevance", 0)}%'
                        )

                        col2.metric(
                            "Answer Coverage",
                            f'{scores.get("answer_coverage", 0)}%'
                        )

                        col3, col4 = st.columns(2)

                        faithfulness = scores.get(
                            "ragas_faithfulness"
                        )

                        relevancy = scores.get(
                            "answer_relevancy"
                        )

                        col3.metric(
                            "RAGAS Faithfulness",
                            f"{faithfulness}%"
                            if faithfulness is not None else "N/A"
                        )

                        col4.metric(
                            "Answer Relevancy",
                            f"{relevancy}%"
                            if relevancy is not None else "N/A"
                        )

                        if scores.get("ragas_error"):

                            st.warning(
                                f'RAGAS issue: {scores["ragas_error"]}'
                            )

                    display_sources(sources)

            else:

                answer = (
                    "I could not determine the question category. "
                    "Please try rephrasing your question."
                )

                st.warning(answer)

            # SAVE ASSISTANT MESSAGE

            assistant_message = {
                "role": "assistant",
                "content": answer,
                "sources": sources,
                "evaluation": scores
            }

            st.session_state.messages.append(
                assistant_message
            )

            # FEEDBACK FOR THE NEW ANSWER

            message_index = len(st.session_state.messages) - 1

            display_feedback(
                assistant_message,
                message_index
            )

        except Exception as error:

            answer = (
                "An error occurred while generating the answer. "
                "Please check Ollama, ChromaDB and the project modules."
            )

            st.error(answer)
            st.exception(error)

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
                "sources": [],
                "evaluation": None
            })


# =====================================================
# 14. FOOTER
# =====================================================

st.divider()

st.caption(
    "PharmaGPT | AI-Powered Pharmaceutical Knowledge Assistant"
)

st.caption(
    "For educational and research purposes. "
    "Do not use generated answers as a substitute for "
    "approved pharmaceutical procedures, regulatory guidance "
    "or qualified professional review."
)
