
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "BAAI/bge-reranker-v2-m3"

MAX_LENGTH = 512
BATCH_SIZE = 4


# ==========================================
# 1. LOAD RERANKER MODEL
# ==========================================

def load_reranker():

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading BGE Reranker on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        use_kernels=False
    )

    model.to(device)
    model.eval()

    print("Reranker loaded successfully!")

    return tokenizer, model, device


# ==========================================
# 2. RERANK CANDIDATE CHUNKS
# ==========================================

def rerank(
    question,
    candidates,
    tokenizer,
    model,
    device,
    top_k=5
):
    """
    Score candidate chunks using BGE Reranker.

    Sort candidates by relevance score.
    Return the highest-scoring top-k chunks.
    """

    scored_results = []

    # Process candidates in small batches
    for start in range(0, len(candidates), BATCH_SIZE):

        batch = candidates[start:start + BATCH_SIZE]

        # Prepare question-document pairs
        questions = [question] * len(batch)

        documents = [
            candidate["content"]
            for candidate in batch
        ]

        inputs = tokenizer(
            questions,
            documents,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        # Move inputs to GPU or CPU
        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        # Calculate relevance scores
        with torch.inference_mode():

            logits = model(**inputs).logits

            scores = torch.sigmoid(logits).squeeze(-1)

        # Store scores with original candidate information
        for candidate, score in zip(batch, scores):

            result = candidate.copy()

            result["rerank_score"] = float(score.item())

            scored_results.append(result)

    # Sort by reranker score, highest first
    scored_results.sort(
        key=lambda item: item["rerank_score"],
        reverse=True
    )

    # Assign new ranking positions
    for rank, result in enumerate(scored_results, start=1):
        result["rerank_rank"] = rank

    return scored_results[:top_k]
