
from langchain_core.documents import Document

from src.document_analytics import (
    record_document_usage,
    get_document_usage,
    get_total_retrievals
)

documents = [
    Document(
        page_content="Process validation information",
        metadata={
            "source": "GMP_Guidelines.pdf",
            "page": 5
        }
    ),
    Document(
        page_content="Quality assurance information",
        metadata={
            "source": "FDA_Validation.pdf",
            "page": 10
        }
    ),
    Document(
        page_content="Manufacturing information",
        metadata={
            "source": "GMP_Guidelines.pdf",
            "page": 8
        }
    )
]

record_document_usage(
    "What is pharmaceutical process validation?",
    documents
)

print("Document usage recorded!")

print("\nDocument Analytics:")

for item in get_document_usage():
    print(item)

print("\nTotal retrievals:", get_total_retrievals())
