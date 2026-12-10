
from src.question_router import route_question

questions = [
    "What is RAG?",
    "What are embeddings?",
    "How does this assistant work?",
    "What is pharmaceutical process validation?",
    "Explain GMP guidelines",
    "What is CAPA?",
    "What is the capital of Japan?"
]

for question in questions:

    result = route_question(question)

    print(f"Question: {question}")
    print(f"Route: {result}")
    print("-" * 50)
