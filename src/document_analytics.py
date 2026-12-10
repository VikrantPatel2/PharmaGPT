
import csv
from pathlib import Path
from datetime import datetime
from collections import Counter

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

ANALYTICS_FILE = REPORT_DIR / "document_analytics.csv"


def record_document_usage(question, documents):

    file_exists = ANALYTICS_FILE.exists()

    with open(
        ANALYTICS_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "timestamp",
                "question",
                "document",
                "page"
            ]
        )

        if not file_exists:
            writer.writeheader()

        for doc in documents:

            metadata = doc.metadata or {}

            document_name = metadata.get(
                "source",
                "Unknown document"
            )

            page = metadata.get(
                "page",
                "Unknown"
            )

            writer.writerow({
                "timestamp": datetime.now().isoformat(
                    timespec="seconds"
                ),
                "question": question,
                "document": document_name,
                "page": page
            })


def get_document_usage():

    if not ANALYTICS_FILE.exists():
        return []

    usage = Counter()

    with open(
        ANALYTICS_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            usage[row["document"]] += 1

    results = []

    for document, count in usage.most_common():

        results.append({
            "document": document,
            "retrieval_count": count
        })

    return results


def get_total_retrievals():

    results = get_document_usage()

    return sum(
        item["retrieval_count"]
        for item in results
    )
