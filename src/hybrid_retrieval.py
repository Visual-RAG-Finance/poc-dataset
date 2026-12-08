
import json
import logging
import time
import threading
from pathlib import Path

import psutil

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

RAM_MONITOR_INTERVAL = 0.05  # 50 milliseconds

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# ==========================================
# RAM MONITOR
# ==========================================

def monitor_ram(process, stop_event, peak_ram):

    while not stop_event.wait(RAM_MONITOR_INTERVAL):

        current_ram = (
            process.memory_info().rss / (1024 ** 2)
        )

        if current_ram > peak_ram[0]:
            peak_ram[0] = current_ram


# ==========================================
# 1. DENSE RETRIEVAL
# ==========================================

def dense_search(
    question,
    chunks,
    embeddings,
    normalized_embeddings,
    top_k=20
):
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

    print("=" * 65)
    print("HYBRID RETRIEVAL - RRF PIPELINE")
    print("=" * 65)

    # ======================================
    # 1. INITIALIZE RAM MONITOR
    # ======================================

    process = psutil.Process()

    ram_before_mb = (
        process.memory_info().rss / (1024 ** 2)
    )

    peak_ram = [ram_before_mb]

    stop_event = threading.Event()

    ram_thread = threading.Thread(
        target=monitor_ram,
        args=(process, stop_event, peak_ram),
        daemon=True
    )

    ram_thread.start()

    total_start = time.perf_counter()

    # ======================================
    # 2. LOAD DATA
    # ======================================

    logging.info("Loading data...")

    load_start = time.perf_counter()

    chunks, metadata, embeddings, queries = load_data()

    data_loading_time = time.perf_counter() - load_start

    logging.info(f"Loaded {len(chunks)} chunks.")
    logging.info(f"Loaded {len(queries)} questions.")

    ram_after_loading_mb = (
        process.memory_info().rss / (1024 ** 2)
    )

    # ======================================
    # 3. PREPARE RETRIEVAL INDEXES
    # ======================================

    logging.info("Preparing Dense Retrieval index...")

    index_start = time.perf_counter()

    normalized_embeddings = prepare_dense_index(embeddings)

    logging.info("Building BM25 index...")

    bm25 = build_bm25(chunks)

    index_preparation_time = time.perf_counter() - index_start

    logging.info("Retrieval indexes ready.")

    ram_after_index_mb = (
        process.memory_info().rss / (1024 ** 2)
    )

    # ======================================
    # 4. PROCESS ALL QUESTIONS
    # ======================================

    all_results = []

    retrieval_start = time.perf_counter()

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

        query_output = {
            "query_id": query_id,
            "question": question,
            "dense_results": dense_results,
            "bm25_results": bm25_results,
            "rrf_results": fused_results
        }

        all_results.append(query_output)

    retrieval_time = time.perf_counter() - retrieval_start

    # ======================================
    # 5. SAVE RESULTS
    # ======================================

    output = {
        "method": "Hybrid Retrieval - Reciprocal Rank Fusion",
        "rrf_k": RRF_K,
        "dense_top_k": RETRIEVAL_TOP_K,
        "bm25_top_k": RETRIEVAL_TOP_K,
        "fusion_top_k": FUSION_TOP_K,
        "total_queries": len(all_results),

        "data_loading_time_seconds": round(
            data_loading_time, 4
        ),
        "index_preparation_time_seconds": round(
            index_preparation_time, 4
        ),
        "retrieval_time_seconds": round(
            retrieval_time, 4
        ),

        "ram_before_mb": round(ram_before_mb, 2),
        "ram_after_loading_mb": round(
            ram_after_loading_mb, 2
        ),
        "ram_after_index_preparation_mb": round(
            ram_after_index_mb, 2
        ),

        "results": all_results
    }

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    total_time = time.perf_counter() - total_start

    # ======================================
    # 6. STOP RAM MONITOR
    # ======================================

    stop_event.set()
    ram_thread.join()

    ram_after_processing_mb = (
        process.memory_info().rss / (1024 ** 2)
    )

    peak_ram_mb = round(peak_ram[0], 2)

    # ======================================
    # 7. UPDATE PERFORMANCE RESULTS
    # ======================================

    output["ram_after_processing_mb"] = round(
        ram_after_processing_mb, 2
    )

    output["peak_ram_mb"] = peak_ram_mb

    output["total_execution_time_seconds"] = round(
        total_time, 4
    )

    with open(RESULTS_FILE, "w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ======================================
    # 8. DISPLAY SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("HYBRID RETRIEVAL PERFORMANCE SUMMARY")
    print("=" * 65)

    print(f"Total questions: {len(all_results)}")
    print(f"Chunks: {len(chunks)}")

    print("\nEXECUTION TIME")
    print("-" * 65)

    print(f"Data loading: {data_loading_time:.2f} seconds")
    print(f"Index preparation: {index_preparation_time:.2f} seconds")
    print(f"Question retrieval: {retrieval_time:.2f} seconds")
    print(f"Total execution: {total_time:.2f} seconds")

    print("\nRAM USAGE")
    print("-" * 65)

    print(f"RAM before: {ram_before_mb:.2f} MB")
    print(f"RAM after loading: {ram_after_loading_mb:.2f} MB")
    print(f"RAM after index preparation: {ram_after_index_mb:.2f} MB")
    print(f"RAM after processing: {ram_after_processing_mb:.2f} MB")
    print(f"Peak sampled RAM: {peak_ram_mb:.2f} MB")

    print(f"\nResults saved to: {RESULTS_FILE}")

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
    print("HYBRID RETRIEVAL COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
