import os
from sentence_transformers import SentenceTransformer, CrossEncoder

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2"
)

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL",
    "BAAI/bge-reranker-base"
)


def main():
    print("\nDownloading the embedding model...")
    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cpu"
    )
    embedding = embedding_model.encode(
        ["AI agent business partnership"],
        normalize_embeddings=True
    )
    print(f"Embedding model ready. Dimensions: {len(embedding[0])}")

    print("\nDownloading the reranker model...")
    reranker = CrossEncoder(
        RERANKER_MODEL,
        device="cpu"
    )
    scores = reranker.predict([
        (
            "Find business partnership opportunities",
            "We are looking for technology partners."
        )
    ])
    print(f"Reranker model ready. Test score: {scores[0]}")

    print("\nBoth AI models downloaded and tested successfully.")


if __name__ == "__main__":
    main()
