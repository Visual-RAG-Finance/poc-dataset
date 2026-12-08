
import json
import logging
from pathlib import Path

from evaluation import (
    load_data,
    prepare_dense_index,
    embed_query,
    tokenize,
    build_bm25
)


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_FILE = RESULTS_DIR / "hybrid_retrieval_results.json"

RRF_K = 60
RETRIEVAL_TOP_K = 20
FUSION_TOP_K = 20

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# ==========================================
# 1. DENSE RETRIEVAL
# ==========================================

def dense_search(question, chunks, embeddings, normalized_embeddings, top_k=20):
    """
    Retrieve the top-k chunks using BGE-M3 cosine similarity.
    """

    query_embedding = embed_query(question)
    query_embedding = query_embedding / (
        (query_embedding ** 2).sum() ** 0.5
    )

    similarities = normalized_embeddings @ query_embedding

    top_indices = similarities.argsort()[::-1][:top_k]

    results = []

    for rank, index in enumerate(top_indices, start=1):
        chunk = chunks[int(index)]

        results.append({
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "score": float(similarities[index]),
            "company": chunk["company"],
            "document": chunk["document"],
            "page": chunk["page"],
            "content": chunk["content"]
        })

    return results


# ==========================================
# 2. BM25 KEYWORD RETRIEVAL
# ==========================================

def bm25_search(question, chunks, bm25, top_k=20):
    """
    Retrieve the top-k chunks using BM25 keyword matching.
    """

    tokenized_query = tokenize(question)
    scores = bm25.get_scores(tokenized_query)

    top_indices = scores.argsort()[::-1][:top_k]

    results = []

    for rank, index in enumerate(top_indices, start=1):
        chunk = chunks[int(index)]

        results.append({
            "rank": rank,
            "chunk_id": chunk["chunk_id"],
            "score": float(scores[index]),
            "company": chunk["company"],
            "document": chunk["document"],
            "page": chunk["page"],
            "content": chunk["content"]
        })

    return results


# ==========================================
# 3. RECIPROCAL RANK FUSION (RRF)
# ==========================================

def reciprocal_rank_fusion(
    dense_results,
    bm25_results,
    k=60,
    top_k=20
):
    """
    Combine Dense and BM25 rankings using RRF.

    RRF score = sum(1 / (k + rank))
    """

    fused_scores = {}

    # Add Dense Retrieval contributions
    for result in dense_results:

        chunk_id = result["chunk_id"]

        if chunk_id not in fused_scores:
            fused_scores[chunk_id] = {
                "chunk_id": chunk_id,
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
                "company": result["company"],
                "document": result["document"],
                "page": result["page"],
                "content": result["content"]
            }

        fused_scores[chunk_id]["rrf_score"] += (
            1 / (k + result["rank"])
        )

        fused_scores[chunk_id]["dense_rank"] = result["rank"]

    # Add BM25 contributions
    for result in bm25_results:

        chunk_id = result["chunk_id"]

        if chunk_id not in fused_scores:
            fused_scores[chunk_id] = {
                "chunk_id": chunk_id,
                "rrf_score": 0.0,
                "dense_rank": None,
                "bm25_rank": None,
                "company": result["company"],
                "document": result["document"],
                "page": result["page"],
                "content": result["content"]
            }

        fused_scores[chunk_id]["rrf_score"] += (
            1 / (k + result["rank"])
        )

        fused_scores[chunk_id]["bm25_rank"] = result["rank"]

    # Sort by combined RRF score
    ranked_results = sorted(
        fused_scores.values(),
        key=lambda item: item["rrf_score"],
        reverse=True
    )

    return ranked_results[:top_k]


# ==========================================
# 4. MAIN FUNCTION
# ==========================================
def main():

    logging.info("Starting Hybrid Retrieval...")

    # ======================================
    # 1. LOAD DATA
    # ======================================

    chunks, metadata, embeddings, queries = load_data()

    logging.info(f"Loaded {len(chunks)} chunks.")
    logging.info(f"Loaded {len(queries)} questions.")

    # Prepare Dense Retrieval
    normalized_embeddings = prepare_dense_index(embeddings)

    # Build BM25 index
    logging.info("Building BM25 index...")

    bm25 = build_bm25(chunks)

    logging.info("BM25 index ready.")

    # ======================================
    # 2. PROCESS ALL QUESTIONS
    # ======================================

    all_results = []

    for query_number, query in enumerate(queries, start=1):

        query_id = query["query_id"]
        question = query["question"]

        logging.info(
            f"Processing question {query_number}/{len(queries)}: {query_id}"
        )

        # Dense Retrieval: Top 20
        dense_results = dense_search(
            question,
            chunks,
            embeddings,
            normalized_embeddings,
            top_k=RETRIEVAL_TOP_K
        )

        # BM25 Retrieval: Top 20
        bm25_results = bm25_search(
            question,
            chunks,
            bm25,
            top_k=RETRIEVAL_TOP_K
        )

        # RRF Fusion: Top 20
        fused_results = reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            k=RRF_K,
            top_k=FUSION_TOP_K
        )

        # Store results for this question
        query_output = {
            "query_id": query_id,
            "question": question,
            "dense_results": dense_results,
            "bm25_results": bm25_results,
            "rrf_results": fused_results
        }

        all_results.append(query_output)

    # ======================================
    # 3. SAVE ALL RESULTS
    # ======================================

    output = {
        "method": "Hybrid Retrieval - Reciprocal Rank Fusion",
        "rrf_k": RRF_K,
        "dense_top_k": RETRIEVAL_TOP_K,
        "bm25_top_k": RETRIEVAL_TOP_K,
        "fusion_top_k": FUSION_TOP_K,
        "total_queries": len(all_results),
        "results": all_results
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:
        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    logging.info(f"Results saved to: {RESULTS_FILE}")

    # ======================================
    # 4. DISPLAY SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("HYBRID RETRIEVAL - RRF SUMMARY")
    print("=" * 65)

    print(f"Total questions processed: {len(all_results)}")
    print(f"Dense candidates per question: {RETRIEVAL_TOP_K}")
    print(f"BM25 candidates per question: {RETRIEVAL_TOP_K}")
    print(f"RRF final results per question: {FUSION_TOP_K}")

    print("\nQUESTION SUMMARY")
    print("-" * 65)

    for result in all_results:

        print(
            f"{result['query_id']} | "
            f"Dense: {len(result['dense_results'])} | "
            f"BM25: {len(result['bm25_results'])} | "
            f"RRF: {len(result['rrf_results'])}"
        )

    print("\n" + "=" * 65)
    print("ALL HYBRID RETRIEVAL COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
