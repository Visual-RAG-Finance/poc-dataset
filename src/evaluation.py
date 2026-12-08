
import json
import logging
import re
from pathlib import Path

import numpy as np
import requests
from rank_bm25 import BM25Okapi


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

CHUNKS_FILE = PROJECT_DIR / "data" / "chunks.json"
EMBEDDINGS_FILE = PROJECT_DIR / "data" / "embeddings.npy"
METADATA_FILE = PROJECT_DIR / "data" / "embedding_metadata.json"
QUERIES_FILE = PROJECT_DIR / "queries" / "test_queries.json"

RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_FILE = RESULTS_DIR / "evaluation_results.json"

OLLAMA_URL = "http://localhost:11434/api/embed"
MODEL_NAME = "bge-m3:latest"

TOP_K = 5
REQUEST_TIMEOUT = 180

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# ==========================================
# LOAD DATA
# ==========================================

def load_json(file_path: Path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_data():

    chunks = load_json(CHUNKS_FILE)
    metadata = load_json(METADATA_FILE)
    queries = load_json(QUERIES_FILE)

    embeddings = np.load(EMBEDDINGS_FILE)

    if len(chunks) != len(embeddings):
        raise ValueError("Chunk and embedding counts do not match.")

    if len(chunks) != len(metadata):
        raise ValueError("Chunk and metadata counts do not match.")

    for chunk, meta in zip(chunks, metadata):
        if chunk["chunk_id"] != meta["chunk_id"]:
            raise ValueError("Chunk and metadata order mismatch.")

    logging.info(f"Loaded {len(chunks)} chunks.")
    logging.info(f"Loaded {len(queries)} questions.")
    logging.info(f"Embedding shape: {embeddings.shape}")

    return chunks, metadata, embeddings, queries


# ==========================================
# DENSE RETRIEVAL
# ==========================================

def embed_query(query: str) -> np.ndarray:
    """Convert one question into a BGE-M3 embedding."""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "input": query
        },
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    embeddings = result.get("embeddings")

    if not embeddings:
        raise ValueError("Ollama returned no query embedding.")

    return np.asarray(embeddings[0], dtype=np.float32)


def prepare_dense_index(embeddings):

    """Normalize document vectors for cosine similarity."""

    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)

    if np.any(norms == 0):
        raise ValueError("Zero-length document embedding found.")

    return embeddings / norms


def dense_search(query, dense_index, chunks):

    query_vector = embed_query(query)

    if query_vector.shape[0] != dense_index.shape[1]:
        raise ValueError("Query and document embedding dimensions differ.")

    query_norm = np.linalg.norm(query_vector)

    if query_norm == 0:
        raise ValueError("Query embedding has zero length.")

    query_vector = query_vector / query_norm

    scores = dense_index @ query_vector

    top_indices = np.argsort(scores)[::-1][:TOP_K]

    return [
        {
            "chunk_id": chunks[int(index)]["chunk_id"],
            "score": float(scores[index])
        }
        for index in top_indices
    ]


# ==========================================
# KEYWORD RETRIEVAL
# ==========================================

def tokenize(text):

    return re.findall(r"\b\w+\b", text.lower())


def build_bm25(chunks):

    tokenized_corpus = [
        tokenize(chunk["content"])
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_corpus)


def keyword_search(query, bm25, chunks):

    query_tokens = tokenize(query)

    scores = bm25.get_scores(query_tokens)

    top_indices = np.argsort(scores)[::-1][:TOP_K]

    return [
        {
            "chunk_id": chunks[int(index)]["chunk_id"],
            "score": float(scores[index])
        }
        for index in top_indices
    ]


# ==========================================
# EVALUATION METRICS
# ==========================================

def calculate_metrics(results, expected_ids):

    retrieved_ids = [
        result["chunk_id"]
        for result in results
    ]

    expected_ids = set(expected_ids)

    # Recall@5
    relevant_found = len(
        set(retrieved_ids) & expected_ids
    )

    recall = relevant_found / len(expected_ids)

    # Reciprocal Rank
    reciprocal_rank = 0.0

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        if chunk_id in expected_ids:
            reciprocal_rank = 1.0 / rank
            break

    return recall, reciprocal_rank


# ==========================================
# MAIN EVALUATION
# ==========================================

def main():

    print("=" * 60)
    print("DENSE vs BM25 RETRIEVAL EVALUATION")
    print("=" * 60)

    # 1. Load dataset
    chunks, metadata, embeddings, queries = load_data()

    # 2. Prepare retrieval systems
    logging.info("Preparing dense retrieval index...")

    dense_index = prepare_dense_index(embeddings)

    logging.info("Building BM25 index...")

    bm25 = build_bm25(chunks)

    # 3. Evaluate questions
    detailed_results = []

    dense_recalls = []
    dense_mrrs = []

    bm25_recalls = []
    bm25_mrrs = []

    answerable_queries = [
        query for query in queries
        if query.get("is_answerable", True)
    ]

    logging.info(
        f"Evaluating {len(answerable_queries)} answerable questions."
    )

    for position, item in enumerate(answerable_queries, start=1):

        query_id = item["query_id"]
        question = item["question"]
        expected_ids = item["expected_chunk_ids"]

        logging.info(
            f"Question {position}/{len(answerable_queries)}: {query_id}"
        )

        # Dense retrieval
        dense_results = dense_search(
            question,
            dense_index,
            chunks
        )

        # BM25 retrieval
        bm25_results = keyword_search(
            question,
            bm25,
            chunks
        )

        # Calculate metrics
        dense_recall, dense_mrr = calculate_metrics(
            dense_results,
            expected_ids
        )

        bm25_recall, bm25_mrr = calculate_metrics(
            bm25_results,
            expected_ids
        )

        dense_recalls.append(dense_recall)
        dense_mrrs.append(dense_mrr)

        bm25_recalls.append(bm25_recall)
        bm25_mrrs.append(bm25_mrr)

        detailed_results.append({
            "query_id": query_id,
            "question": question,
            "expected_chunk_ids": expected_ids,

            "dense": {
                "results": dense_results,
                "recall_at_5": dense_recall,
                "mrr": dense_mrr
            },

            "bm25": {
                "results": bm25_results,
                "recall_at_5": bm25_recall,
                "mrr": bm25_mrr
            }
        })

    # 4. Calculate average metrics
    summary = {
        "total_questions": len(queries),
        "answerable_questions": len(answerable_queries),
        "top_k": TOP_K,

        "dense": {
            "recall_at_5": float(np.mean(dense_recalls)),
            "mrr": float(np.mean(dense_mrrs))
        },

        "bm25": {
            "recall_at_5": float(np.mean(bm25_recalls)),
            "mrr": float(np.mean(bm25_mrrs))
        }
    }

    # 5. Save results
    output = {
        "summary": summary,
        "details": detailed_results
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4, ensure_ascii=False)

    # 6. Display comparison
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total questions: {len(queries)}")
    print(f"Answerable questions: {len(answerable_queries)}")

    print("\n{:<20} {:<15} {:<15}".format(
        "Method", "Recall@5", "MRR"
    ))

    print("-" * 50)

    print("{:<20} {:<15.4f} {:<15.4f}".format(
        "BGE-M3 Dense",
        summary["dense"]["recall_at_5"],
        summary["dense"]["mrr"]
    ))

    print("{:<20} {:<15.4f} {:<15.4f}".format(
        "BM25",
        summary["bm25"]["recall_at_5"],
        summary["bm25"]["mrr"]
    ))

    print("\nDetailed results saved to:")
    print(RESULTS_FILE)

    print("=" * 60)


if __name__ == "__main__":
    main()
