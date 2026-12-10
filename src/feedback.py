
import csv
from pathlib import Path
from datetime import datetime

FEEDBACK_DIR = Path("reports")
FEEDBACK_DIR.mkdir(exist_ok=True)

FEEDBACK_FILE = FEEDBACK_DIR / "user_feedback.csv"


def save_feedback(question, answer, rating, comment=""):

    file_exists = FEEDBACK_FILE.exists()

    with open(
        FEEDBACK_FILE,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "timestamp",
                "question",
                "answer",
                "rating",
                "comment"
            ]
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow({
            "timestamp": datetime.now().isoformat(
                timespec="seconds"
            ),
            "question": question,
            "answer": answer,
            "rating": rating,
            "comment": comment
        })

    return True


def get_feedback_summary():

    if not FEEDBACK_FILE.exists():
        return {
            "total_feedback": 0,
            "helpful": 0,
            "not_helpful": 0,
            "satisfaction_rate": 0
        }

    with open(
        FEEDBACK_FILE,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        rows = list(csv.DictReader(file))

    total = len(rows)

    helpful = sum(
        1 for row in rows
        if row["rating"] == "Helpful"
    )

    not_helpful = sum(
        1 for row in rows
        if row["rating"] == "Not Helpful"
    )

    satisfaction = (
        helpful / total * 100
        if total > 0 else 0
    )

    return {
        "total_feedback": total,
        "helpful": helpful,
        "not_helpful": not_helpful,
        "satisfaction_rate": round(satisfaction, 2)
    }
