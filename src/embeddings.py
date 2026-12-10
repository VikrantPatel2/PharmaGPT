
from langchain_ollama import OllamaEmbeddings
from text_splitter import split_documents
from document_loader import load_pdf_documents


def create_embedding_model():

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    return embeddings


if __name__ == "__main__":

    print("\nLoading pharmaceutical documents...")

    documents = load_pdf_documents()

    print("\nCreating text chunks...")

    chunks = split_documents(documents)

    print(f"\nTotal chunks: {len(chunks)}")

    print("\nLoading embedding model...")

    embedding_model = create_embedding_model()

    # Test with only 3 chunks initially
    sample_chunks = chunks[:3]

    print("\nGenerating embeddings...")

    vectors = embedding_model.embed_documents(
        [chunk.page_content for chunk in sample_chunks]
    )

    print("\n========== EMBEDDING RESULTS ==========")

    print("Chunks tested:", len(vectors))
    print("Vector dimensions:", len(vectors[0]))

    print("\nFirst vector preview:")
    print(vectors[0][:10])

    print("\nEmbedding generation successful!")
