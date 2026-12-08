
import json
import logging
import time
from pathlib import Path

import torch

from reranker import load_reranker, rerank


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_DIR / "results" / "hybrid_retrieval_results.json"
)

OUTPUT_FILE = (
    PROJECT_DIR / "results" / "reranked_results.json"
)

FINAL_TOP_K = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# ==========================================
# 1. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("BGE RERANKING PIPELINE")
    print("=" * 65)

    # ======================================
    # 1. LOAD EXISTING RRF RESULTS
    # ======================================

    logging.info("Loading hybrid retrieval results...")

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        hybrid_data = json.load(file)

    queries = hybrid_data["results"]

    logging.info(f"Loaded {len(queries)} questions.")

    # ======================================
    # 2. LOAD BGE RERANKER
    # ======================================

    tokenizer, model, device = load_reranker()

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ======================================
    # 3. RERANK ALL QUESTIONS
    # ======================================

    all_results = []

    total_start = time.perf_counter()

    for query_number, query_data in enumerate(queries, start=1):

        query_id = query_data["query_id"]
        question = query_data["question"]

        candidates = query_data["rrf_results"]

        logging.info(
            f"Reranking question {query_number}/{len(queries)}: {query_id}"
        )

        query_start = time.perf_counter()

        reranked_results = rerank(
            question=question,
            candidates=candidates,
            tokenizer=tokenizer,
            model=model,
            device=device,
            top_k=FINAL_TOP_K
        )

        query_time = time.perf_counter() - query_start

        # Store results
        query_output = {
            "query_id": query_id,
            "question": question,
            "candidate_count": len(candidates),
            "final_top_k": FINAL_TOP_K,
            "reranking_time_seconds": round(query_time, 4),
            "reranked_results": reranked_results
        }

        all_results.append(query_output)

    total_time = time.perf_counter() - total_start

    # ======================================
    # 4. MEASURE GPU MEMORY
    # ======================================

    gpu_memory_mb = None

    if device == "cuda":

        gpu_memory_mb = round(
            torch.cuda.max_memory_allocated() / (1024 ** 2),
            2
        )

    # ======================================
    # 5. SAVE RESULTS
    # ======================================

    output = {
        "method": "Hybrid Retrieval + BGE Reranker v2-M3",
        "source": "hybrid_retrieval_results.json",
        "total_queries": len(all_results),
        "candidates_per_query": 20,
        "final_top_k": FINAL_TOP_K,
        "device": device,
        "total_reranking_time_seconds": round(total_time, 4),
        "average_time_per_query_seconds": round(
            total_time / len(all_results), 4
        ) if all_results else 0,
        "peak_gpu_memory_mb": gpu_memory_mb,
        "results": all_results
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ======================================
    # 6. DISPLAY SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("RERANKING SUMMARY")
    print("=" * 65)

    print(f"Total questions: {len(all_results)}")
    print(f"Candidates per question: 20")
    print(f"Final results per question: {FINAL_TOP_K}")
    print(f"Device: {device}")
    print(f"Total reranking time: {total_time:.2f} seconds")

    if all_results:
        print(
            f"Average time per question: "
            f"{total_time / len(all_results):.2f} seconds"
        )

    if gpu_memory_mb is not None:
        print(f"Peak GPU memory: {gpu_memory_mb:.2f} MB")

    print(f"\nResults saved to: {OUTPUT_FILE}")

    print("\nQUESTION SUMMARY")
    print("-" * 65)

    for result in all_results:

        print(
            f"{result['query_id']} | "
            f"Candidates: {result['candidate_count']} | "
            f"Final: {len(result['reranked_results'])} | "
            f"Time: {result['reranking_time_seconds']:.2f}s"
        )

    print("\n" + "=" * 65)
    print("BGE RERANKING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
