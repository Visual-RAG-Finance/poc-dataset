
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "BAAI/bge-reranker-v2-m3"
MAX_LENGTH = 512

# ==========================================
# 1. INITIALIZATION
# ==========================================

print("=" * 50)
print("BGE RERANKER GPU TEST")
print("=" * 50)

device = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {device}")

if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: CUDA is unavailable. Running on CPU.")

# ==========================================
# 2. LOAD TOKENIZER
# ==========================================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

# ==========================================
# 3. LOAD RERANKER MODEL
# ==========================================

print("Loading reranker model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    use_kernels=False
)

model.to(device)
model.eval()

print("Model loaded successfully!")

# ==========================================
# 4. TEST QUERY AND DOCUMENT
# ==========================================

query = "What was NVIDIA's revenue in fiscal year 2024?"

document = (
    "NVIDIA reported revenue of $60.9 billion "
    "in fiscal year 2024."
)

print("\nPreparing query and document...")

inputs = tokenizer(
    query,
    document,
    return_tensors="pt",
    truncation=True,
    max_length=MAX_LENGTH
)

# Move input tensors to GPU
inputs = {
    key: value.to(device)
    for key, value in inputs.items()
}

# ==========================================
# 5. CALCULATE RELEVANCE SCORE
# ==========================================

print("Calculating relevance score...")

with torch.no_grad():
    logits = model(**inputs).logits

    # Convert raw score into a sigmoid score
    score = torch.sigmoid(logits).item()

# ==========================================
# 6. DISPLAY RESULTS
# ==========================================

print("\n" + "=" * 50)
print("RERANKER RESULT")
print("=" * 50)

print(f"Query: {query}")
print(f"Document: {document}")
print(f"Raw score: {logits.item():.4f}")
print(f"Normalized score: {score:.4f}")

print(f"\nModel device: {next(model.parameters()).device}")

if device == "cuda":
    print(
        f"GPU memory allocated: "
        f"{torch.cuda.memory_allocated(0) / 1024**2:.2f} MB"
    )

print("\nBGE RERANKER TEST COMPLETED!")
