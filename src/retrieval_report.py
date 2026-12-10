
import csv
from pathlib import Path
from datetime import datetime

from src.retriever import load_vector_database


# ==========================================
# CONFIGURATION
# ==========================================

TEST_QUESTIONS = [
    "What is pharmaceutical process validation?",
    "What are the stages of process validation?",
    "What is Good Manufacturing Practice?",
    "What is quality control in pharmaceutical manufacturing?",
    "What is CAPA?"
]

OUTPUT_DIR = Path("reports")

OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================
# EVALUATE RETRIEVAL
# ==========================================

def generate_retrieval_report():

    vector_db = load_vector_database()

    report_data = []

    for question in TEST_QUESTIONS:

        results = vector_db.similarity_search_with_relevance_scores(
            question,
            k=5
        )

        scores = [score for _, score in results]

        average_score = (
            sum(scores) / len(scores)
            if scores else 0
        )

        highest_score = max(scores) if scores else 0

        accepted = sum(
            score >= 0.75 for score in scores
        )

        report_data.append({
            "question": question,
            "retrieved_chunks": len(results),
            "accepted_chunks": accepted,
            "average_relevance": round(average_score, 4),
            "highest_relevance": round(highest_score, 4),
            "evaluation_time": datetime.now().isoformat(
                timespec="seconds"
            )
        })

    return report_data


# ==========================================
# SAVE CSV REPORT
# ==========================================

def save_report(report_data):

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file = OUTPUT_DIR / (
        f"retrieval_report_{timestamp}.csv"
    )

    fieldnames = [
        "question",
        "retrieved_chunks",
        "accepted_chunks",
        "average_relevance",
        "highest_relevance",
        "evaluation_time"
    ]

    with open(
        output_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(report_data)

    print("\nReport successfully generated!")
    print("File location:", output_file.resolve())


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    print("\nRunning PharmaGPT Retrieval Evaluation...")

    report = generate_retrieval_report()

    save_report(report)

    print("\n========== EVALUATION SUMMARY ==========")

    for item in report:

        print("\nQuestion:", item["question"])
        print("Average relevance:", item["average_relevance"])
        print("Accepted chunks:", item["accepted_chunks"])

def get_retrieval_summary():

    report_data = generate_retrieval_report()

    if not report_data:
        return {
            "total_questions": 0,
            "average_relevance": 0,
            "total_retrieved": 0,
            "total_accepted": 0
        }

    total_questions = len(report_data)

    average_relevance = sum(
        item["average_relevance"]
        for item in report_data
    ) / total_questions

    total_retrieved = sum(
        item["retrieved_chunks"]
        for item in report_data
    )

    total_accepted = sum(
        item["accepted_chunks"]
        for item in report_data
    )

    return {
        "total_questions": total_questions,
        "average_relevance": round(average_relevance * 100, 2),
        "total_retrieved": total_retrieved,
        "total_accepted": total_accepted
    }
