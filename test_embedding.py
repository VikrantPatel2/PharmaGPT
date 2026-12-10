
from langchain_ollama import OllamaEmbeddings

print("Testing Nomic embedding model...")

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)

vector = embeddings.embed_query(
    "Pharmaceutical quality control ensures medicine quality."
)

print("\nEmbedding successful!")
print("Vector dimensions:", len(vector))
print("First 10 values:", vector[:10])
