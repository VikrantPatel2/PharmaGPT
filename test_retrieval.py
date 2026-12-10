
from src.retriever import retrieve_documents

question = "What is pharmaceutical process validation?"

documents = retrieve_documents(
    question,
    k=5,
    threshold=0.75
)

print("\n========== FINAL DOCUMENTS ==========")

for doc in documents:

    print("\nSource:", doc.metadata.get("source"))
    print("Page:", doc.metadata.get("page"))
    print("Content:", doc.page_content[:300])
