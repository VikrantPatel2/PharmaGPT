
from langchain_core.documents import Document
from src.evaluation import evaluate_rag


question = "What is pharmaceutical process validation?"

answer = """
Process validation is the collection and evaluation of data
from process design through commercial production. It establishes
scientific evidence that a process can consistently deliver
quality products.
"""

documents = [
    Document(
        page_content="""
        Process validation is the collection and evaluation of data,
        from the process design stage through commercial production,
        which establishes scientific evidence that a process is
        capable of consistently delivering quality products.
        """,
        metadata={
            "source": "FDA_Process_Validation.pdf",
            "page": 4
        }
    )
]

results = evaluate_rag(
    question,
    answer,
    documents
)

print("\n========== PHARMAGPT EVALUATION ==========")

for metric, score in results.items():
    print(f"{metric}: {score}")
