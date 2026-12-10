
from src.feedback import save_feedback, get_feedback_summary

save_feedback(
    question="What is pharmaceutical process validation?",
    answer="Process validation establishes documented evidence that a process consistently produces quality products.",
    rating="Helpful",
    comment="The answer was clear."
)

print("Feedback saved successfully!")

print("\nFeedback Summary:")
print(get_feedback_summary())
