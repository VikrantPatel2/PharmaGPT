
from src.rag_pipeline import generate_answer

test_questions = [
    "What is pharmaceutical process validation?",
    "Explain the importance of quality assurance in pharmaceutical manufacturing.",
    "What are the main principles of WHO GMP?"
]

print("\n========== PHARMAGPT RAG EVALUATION ==========\n")

for index, question in enumerate(test_questions, start=1):

    print(f"\nTEST {index}")
    print("Question:", question)
    print("-" * 60)

    try:
        result = generate_answer(question)

        print("\nGENERATED ANSWER:\n")
        print(result["answer"])

        print("\nSOURCE REFERENCES:")
        for source in result["sources"]:
            print(
                f"- {source['source']} | Page {source['page']}"
            )

    except Exception as error:
        print("Error:", error)

    print("\n" + "=" * 60)

print("\nRAG EVALUATION COMPLETED!")
