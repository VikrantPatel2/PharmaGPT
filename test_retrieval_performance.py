
import time

from src.retriever import load_vector_database


# ==========================================
# TEST QUESTIONS
# ==========================================

TEST_QUESTIONS = [
    "What is pharmaceutical process validation?",
    "What are the stages of process validation?",
    "What is Good Manufacturing Practice?",
    "What is quality control in pharmaceutical manufacturing?",
    "What is CAPA?"
]


# ==========================================
# RETRIEVAL PERFORMANCE TEST
# ==========================================

def evaluate_retrieval():

    vector_db = load_vector_database()

    results_summary = []

    print("\n========== RETRIEVAL PERFORMANCE ==========")

    for question in TEST_QUESTIONS:

        start_time = time.perf_counter()

        results = vector_db.similarity_search_with_relevance_scores(
            question,
            k=5
        )

        retrieval_time = time.perf_counter() - start_time

        scores = [score for _, score in results]

        if scores:

            average_score = sum(scores) / len(scores)
            highest_score = max(scores)

        else:

            average_score = 0
            highest_score = 0

        accepted = sum(
            1 for score in scores if score >= 0.75
        )

        results_summary.append({
            "question": question,
            "retrieved": len(results),
            "accepted": accepted,
            "average_score": average_score,
            "highest_score": highest_score,
            "retrieval_time": retrieval_time
        })

        print("\nQuestion:", question)
        print("Retrieved chunks:", len(results))
        print("Accepted chunks:", accepted)
        print("Average relevance:", round(average_score, 4))
        print("Highest relevance:", round(highest_score, 4))
        print("Retrieval time:", round(retrieval_time, 3), "seconds")

    return results_summary


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    summary = evaluate_retrieval()

    print("\n========== FINAL SUMMARY ==========")

    for result in summary:

        print(
            f"{result['question']} | "
            f"Average Score: {result['average_score']:.4f} | "
            f"Accepted: {result['accepted']} | "
            f"Time: {result['retrieval_time']:.3f}s"
        )
