import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = PROJECT_DIR / "data" / "chunks.json"

TOP_K = 5


# ==========================================
# TOKENIZATION
# ==========================================

def tokenize(text: str) -> list:
    """
    Convert text into lowercase words.

    Example:
    'Apple Total Net Sales 2024'
    becomes:
    ['apple', 'total', 'net', 'sales', '2024']
    """

    return re.findall(r"\b\w+\b", text.lower())


# ==========================================
# LOAD CHUNKS
# ==========================================

def load_chunks() -> list:
    """Load all document chunks from chunks.json."""

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {CHUNKS_FILE}"
        )

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("No chunks found.")

    return chunks


# ==========================================
# BUILD BM25 INDEX
# ==========================================

def build_bm25(chunks: list):
    """Build a BM25 index from all chunk contents."""

    tokenized_corpus = [
        tokenize(chunk["content"])
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return bm25


# ==========================================
# SEARCH
# ==========================================

def search(
    query: str,
    bm25,
    chunks: list,
    top_k: int = TOP_K
) -> list:
    """Search for the most relevant chunks using BM25."""

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    top_indices = scores.argsort()[::-1][:top_k]

    results = []

    for index in top_indices:

        chunk = chunks[int(index)]

        results.append({
            "rank": len(results) + 1,
            "score": float(scores[index]),
            "chunk_id": chunk["chunk_id"],
            "company": chunk["company"],
            "document": chunk["document"],
            "page": chunk["page"],
            "content_type": chunk["content_type"],
            "content": chunk["content"]
        })

    return results


# ==========================================
# MAIN
# ==========================================

def main():

    print("=" * 60)
    print("BM25 KEYWORD RETRIEVAL")
    print("=" * 60)

    # 1. Load chunks
    chunks = load_chunks()

    print(f"Loaded chunks: {len(chunks)}")

    # 2. Build BM25 index
    bm25 = build_bm25(chunks)

    print("BM25 index built successfully!")

    # 3. Ask a question
    query = input("\nEnter your question: ").strip()

    if not query:
        print("Please enter a question.")
        return

    # 4. Retrieve top 5 chunks
    results = search(query, bm25, chunks)

    # 5. Display results
    print("\n" + "=" * 60)
    print(f"QUERY: {query}")
    print("=" * 60)

    for result in results:

        print(f"\nRank: {result['rank']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Company: {result['company']}")
        print(f"Page: {result['page']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Content Type: {result['content_type']}")

        print("\nContent:")
        print(result["content"][:700])

        print("-" * 60)


if __name__ == "__main__":
    main()
