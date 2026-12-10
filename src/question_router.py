
# ==========================================
# PHARMAGPT QUESTION ROUTER
# ==========================================

GENERAL_TOPICS = [
    "rag",
    "retrieval augmented generation",
    "embedding",
    "vector database",
    "chromadb",
    "ollama",
    "llm",
    "large language model",
    "langchain",
    "streamlit",
    "prompt engineering",
    "generative ai",
    "artificial intelligence",
    "machine learning",
    "pharmagpt",
    "chatbot",
    "how does this system work",
    "how does this application work",
    "how does this assistant work",
    "technology behind this"
]

PHARMACEUTICAL_TOPICS = [
    "pharmaceutical",
    "validation",
    "manufacturing",
    "gmp",
    "good manufacturing practice",
    "quality control",
    "quality assurance",
    "batch record",
    "sop",
    "capa",
    "dissolution",
    "stability",
    "tablet",
    "drug",
    "medicine",
    "production",
    "contamination",
    "deviation",
    "pharma",
    "sterilization",
    "impurity",
    "assay",
    "dissolution testing",
    "raw material",
    "finished product"
]


def route_question(question):

    question = question.lower().strip()

    # Check general AI questions
    if any(topic in question for topic in GENERAL_TOPICS):
        return "general"

    # Check pharmaceutical questions
    if any(topic in question for topic in PHARMACEUTICAL_TOPICS):
        return "pharmaceutical"

    # Unrelated questions
    return "unsupported"
