
import json
import logging
from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

QUERIES_FILE = PROJECT_DIR / "queries" / "test_queries.json"

BASELINE_FILE = PROJECT_DIR / "results" / "evaluation_results.json"

HYBRID_FILE = (
    PROJECT_DIR / "results" / "hybrid_retrieval_results.json"
)

RERANKED_FILE = (
    PROJECT_DIR / "results" / "reranked_results.json"
)

OUTPUT_FILE = (
    PROJECT_DIR / "results" / "retrieval_comparison_results.json"
)

TOP_K = 5

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


# ==========================================
# 1. LOAD JSON
# ==========================================

def load_json(file_path):

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


# ==========================================
# 2. CALCULATE METRICS
# ==========================================

def calculate_metrics(results, expected_ids):

    retrieved_ids = [
        result["chunk_id"]
        for result in results[:TOP_K]
    ]

    expected_ids = set(expected_ids)

    if not expected_ids:
        raise ValueError("Expected chunk IDs cannot be empty.")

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
# 3. MAIN EVALUATION
# ==========================================

def main():

    print("=" * 65)
    print("RETRIEVAL METHODS COMPARISON")
    print("=" * 65)

    # Load all existing results
    logging.info("Loading benchmark questions...")
    queries = load_json(QUERIES_FILE)

    logging.info("Loading baseline evaluation...")
    baseline_data = load_json(BASELINE_FILE)

    logging.info("Loading hybrid retrieval results...")
    hybrid_data = load_json(HYBRID_FILE)

    logging.info("Loading reranked results...")
    reranked_data = load_json(RERANKED_FILE)

    # Create lookup dictionaries using query IDs
    baseline_lookup = {
        item["query_id"]: item
        for item in baseline_data["details"]
    }

    hybrid_lookup = {
        item["query_id"]: item
        for item in hybrid_data["results"]
    }

    reranked_lookup = {
        item["query_id"]: item
        for item in reranked_data["results"]
    }

    # Evaluate answerable questions only
    answerable_queries = [
        query for query in queries
        if query.get("is_answerable", True)
    ]

    logging.info(
        f"Evaluating {len(answerable_queries)} answerable questions."
    )

    # Store metric values
    methods = [
        "dense",
        "bm25",
        "rrf",
        "reranker"
    ]

    recalls = {method: [] for method in methods}
    mrrs = {method: [] for method in methods}

    detailed_results = []

    # ======================================
    # 4. EVALUATE EACH QUESTION
    # ======================================

    for position, query in enumerate(answerable_queries, start=1):

        query_id = query["query_id"]
        question = query["question"]
        expected_ids = query["expected_chunk_ids"]

        logging.info(
            f"Evaluating question {position}/{len(answerable_queries)}: "
            f"{query_id}"
        )

        # Make sure all required results exist
        if query_id not in baseline_lookup:
            raise ValueError(f"Missing baseline results: {query_id}")

        if query_id not in hybrid_lookup:
            raise ValueError(f"Missing hybrid results: {query_id}")

        if query_id not in reranked_lookup:
            raise ValueError(f"Missing reranked results: {query_id}")

        # Dense and BM25: existing baseline top 5
        dense_results = baseline_lookup[query_id]["dense"]["results"]

        bm25_results = baseline_lookup[query_id]["bm25"]["results"]

        # RRF: take the first five from fusion top 20
        rrf_results = hybrid_lookup[query_id]["rrf_results"][:TOP_K]

        # BGE Reranker: already returns final top 5
        reranker_results = (
            reranked_lookup[query_id]["reranked_results"]
        )

        question_results = {
            "dense": dense_results,
            "bm25": bm25_results,
            "rrf": rrf_results,
            "reranker": reranker_results
        }

        query_output = {
            "query_id": query_id,
            "question": question,
            "expected_chunk_ids": expected_ids,
            "methods": {}
        }

        for method, results in question_results.items():

            recall, mrr = calculate_metrics(
                results,
                expected_ids
            )

            recalls[method].append(recall)
            mrrs[method].append(mrr)

            query_output["methods"][method] = {
                "retrieved_chunk_ids": [
                    item["chunk_id"]
                    for item in results[:TOP_K]
                ],
                "recall_at_5": recall,
                "mrr": mrr
            }

        detailed_results.append(query_output)

    # ======================================
    # 5. CALCULATE AVERAGE METRICS
    # ======================================

    summary = {}

    for method in methods:

        summary[method] = {
            "recall_at_5": sum(recalls[method]) / len(recalls[method]),
            "mrr": sum(mrrs[method]) / len(mrrs[method])
        }

    # ======================================
    # 6. SAVE RESULTS
    # ======================================

    output = {
        "evaluation": "Retrieval Methods Comparison",
        "total_questions": len(queries),
        "answerable_questions": len(answerable_queries),
        "top_k": TOP_K,
        "metrics": summary,
        "details": detailed_results
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        json.dump(
            output,
            file,
            indent=4,
            ensure_ascii=False
        )

    # ======================================
    # 7. DISPLAY COMPARISON
    # ======================================

    print("\n" + "=" * 75)
    print("RETRIEVAL EVALUATION SUMMARY")
    print("=" * 75)

    print(f"Total questions: {len(queries)}")
    print(f"Answerable questions: {len(answerable_queries)}")

    print("\n{:<25} {:<18} {:<18}".format(
        "Method", "Recall@5", "MRR"
    ))

    print("-" * 65)

    display_names = {
        "dense": "BGE-M3 Dense",
        "bm25": "BM25",
        "rrf": "Hybrid RRF",
        "reranker": "Hybrid + BGE Reranker"
    }

    for method in methods:

        print("{:<25} {:<18.4f} {:<18.4f}".format(
            display_names[method],
            summary[method]["recall_at_5"],
            summary[method]["mrr"]
        ))

    print("\nResults saved to:")
    print(OUTPUT_FILE)

    print("\n" + "=" * 75)
    print("RETRIEVAL EVALUATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
