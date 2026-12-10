
from src.rag_pipeline import (
    build_context,
    build_prompt,
    build_retrieval_query,
    llm
)

from src.retriever import retrieve_documents


question = "What is pharmaceutical process validation?"

print("\nTesting PharmaGPT RAG Pipeline")

# Retrieve documents
documents = retrieve_documents(
    question,
    k=5
)

print("\nRetrieved documents:", len(documents))

# Build context
context = build_context(documents)

print("\n========== CONTEXT PREVIEW ==========")
print(context[:1500])

# Build prompt
prompt = build_prompt(
    question,
    documents,
    []
)

print("\n========== GENERATING ANSWER ==========")

response = llm.invoke(prompt)

print("\n========== PHARMAGPT ANSWER ==========")
print(response.content)
