
from src.rag_pipeline import generate_answer
from src.retriever import retrieve_documents
from src.evaluation import evaluate_rag

question = "What is pharmaceutical process validation?"

documents = retrieve_documents(question, k=3)

result = generate_answer(question)

scores = evaluate_rag(
    question,
    result["answer"],
    documents
)

print("\n========== PHARMAGPT EVALUATION ==========")

print("\nQuestion:", question)

print("\nGenerated Answer:")
print(result["answer"])

print("\nEvaluation Scores:")
for metric, score in scores.items():
    print(f"{metric}: {score}%")

print("\nSource References:")
for source in result["sources"]:
    print(f"{source['source']} - Page {source['page']}")

print("\n==========================================")
