
from pathlib import Path
from pypdf import PdfReader
from langchain_core.documents import Document

# Locate the project and raw PDF folder
PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"


def load_pdf_documents():
    """Extract text from all PDFs and create LangChain Documents."""

    documents = []

    pdf_files = list(RAW_DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in data/raw!")
        return documents

    print(f"\nFound {len(pdf_files)} PDF files.\n")

    for pdf_file in pdf_files:

        print(f"Processing: {pdf_file.name}")

        try:
            reader = PdfReader(str(pdf_file))

            total_pages = len(reader.pages)
            extracted_pages = 0
            empty_pages = 0

            for page_index, page in enumerate(reader.pages):

                text = page.extract_text() or ""
                text = text.strip()

                if not text:
                    empty_pages += 1
                    continue

                document = Document(
                    page_content=text,
                    metadata={
                        "source": pdf_file.name,
                        "page": page_index + 1,
                        "total_pages": total_pages
                    }
                )

                documents.append(document)
                extracted_pages += 1

            print(f"Total pages: {total_pages}")
            print(f"Pages extracted: {extracted_pages}")
            print(f"Empty pages: {empty_pages}")
            print("-" * 45)

        except Exception as error:
            print(f"Error processing {pdf_file.name}: {error}")

    return documents


if __name__ == "__main__":

    docs = load_pdf_documents()

    print("\n========== EXTRACTION SUMMARY ==========")
    print(f"Total extracted pages: {len(docs)}")

    total_characters = sum(
        len(doc.page_content) for doc in docs
    )

    print(f"Total extracted characters: {total_characters}")

    if docs:
        print("\n========== FIRST PAGE PREVIEW ==========")
        print("Source:", docs[0].metadata["source"])
        print("Page:", docs[0].metadata["page"])
        print("\nExtracted text:\n")
        print(docs[0].page_content[:1000])
