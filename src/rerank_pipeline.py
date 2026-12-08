
import json
import logging
import time
import threading
from pathlib import Path

import psutil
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
RAM_MONITOR_INTERVAL = 0.05  # 50 milliseconds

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
# MAIN FUNCTION
# ==========================================

def main():

    print("=" * 65)
    print("BGE RERANKING PIPELINE")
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

    # ======================================
    # 2. LOAD EXISTING RRF RESULTS
    # ======================================

    logging.info("Loading hybrid retrieval results...")

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        hybrid_data = json.load(file)

    queries = hybrid_data["results"]

    logging.info(f"Loaded {len(queries)} questions.")

    # ======================================
    # 3. LOAD BGE RERANKER
    # ======================================

    tokenizer, model, device = load_reranker()

    ram_after_model_load_mb = (
        process.memory_info().rss / (1024 ** 2)
    )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ======================================
    # 4. RERANK ALL QUESTIONS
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
    # 5. STOP RAM MONITOR
    # ======================================

    stop_event.set()
    ram_thread.join()

    ram_after_reranking_mb = (
        process.memory_info().rss / (1024 ** 2)
    )

    peak_ram_mb = round(peak_ram[0], 2)

    # ======================================
    # 6. MEASURE GPU MEMORY
    # ======================================

    gpu_memory_mb = None

    if device == "cuda":

        gpu_memory_mb = round(
            torch.cuda.max_memory_allocated() / (1024 ** 2),
            2
        )

    # ======================================
    # 7. SAVE RESULTS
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

        "ram_before_mb": round(ram_before_mb, 2),
        "ram_after_model_load_mb": round(
            ram_after_model_load_mb, 2
        ),
        "ram_after_reranking_mb": round(
            ram_after_reranking_mb, 2
        ),
        "peak_ram_mb": peak_ram_mb,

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
    # 8. DISPLAY SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("RERANKING SUMMARY")
    print("=" * 65)

    print(f"Total questions: {len(all_results)}")
    print("Candidates per question: 20")
    print(f"Final results per question: {FINAL_TOP_K}")
    print(f"Device: {device}")

    print(f"Total reranking time: {total_time:.2f} seconds")

    if all_results:
        print(
            f"Average time per question: "
            f"{total_time / len(all_results):.2f} seconds"
        )

    print("\nRAM USAGE")
    print("-" * 65)

    print(f"RAM before: {ram_before_mb:.2f} MB")
    print(f"RAM after model load: {ram_after_model_load_mb:.2f} MB")
    print(f"RAM after reranking: {ram_after_reranking_mb:.2f} MB")
    print(f"Peak RAM: {peak_ram_mb:.2f} MB")

    if gpu_memory_mb is not None:
        print(f"\nPeak GPU memory: {gpu_memory_mb:.2f} MB")

    print(f"\nResults saved to: {OUTPUT_FILE}")

    print("\n" + "=" * 65)
    print("BGE RERANKING COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
