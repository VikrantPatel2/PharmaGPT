
from langchain_text_splitters import RecursiveCharacterTextSplitter
from document_loader import load_pdf_documents


def split_documents(documents):

    # Configure the text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    # Split documents while retaining metadata
    chunks = text_splitter.split_documents(documents)

    return chunks


if __name__ == "__main__":

    print("\nLoading pharmaceutical PDFs...")

    documents = load_pdf_documents()

    print("\nSplitting documents into chunks...")

    chunks = split_documents(documents)

    print("\n========== CHUNKING SUMMARY ==========")

    print(f"Original pages: {len(documents)}")
    print(f"Total chunks: {len(chunks)}")

    if chunks:

        print("\n========== FIRST CHUNK PREVIEW ==========")

        print("Source:", chunks[0].metadata["source"])
        print("Page:", chunks[0].metadata["page"])

        print("\nChunk content:\n")
        print(chunks[0].page_content)

        print("\nChunk characters:", len(chunks[0].page_content))

        print("\n========== CHUNK SIZE ANALYSIS ==========")

        chunk_sizes = [len(chunk.page_content) for chunk in chunks]

        print("Smallest chunk:", min(chunk_sizes))
        print("Largest chunk:", max(chunk_sizes))
        print("Average chunk size:", round(sum(chunk_sizes) / len(chunk_sizes), 2))

    else:
        print("No chunks generated. Check your PDF extraction.")
