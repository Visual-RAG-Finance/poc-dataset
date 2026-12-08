import json
from pathlib import Path

# Project file locations
queries_path = Path("queries/test_queries.json")
chunks_path = Path("data/chunks.json")

# Load JSON files
with open(queries_path, "r", encoding="utf-8-sig") as f:
    queries = json.load(f)

with open(chunks_path, "r", encoding="utf-8-sig") as f:
    chunks = json.load(f)

# Create a lookup dictionary using chunk_id
chunk_lookup = {
    chunk["chunk_id"]: chunk
    for chunk in chunks
}

print("=" * 55)
print("SCRUM-202 DATASET VALIDATION")
print("=" * 55)

print(f"Total questions: {len(queries)}")
print(f"Total chunks: {len(chunks)}")

errors = []

# Check question count
if not 20 <= len(queries) <= 25:
    errors.append(f"Expected 20-25 questions, found {len(queries)}")

# Check duplicate question IDs
query_ids = [q["query_id"] for q in queries]

if len(query_ids) != len(set(query_ids)):
    errors.append("Duplicate query IDs found")

# Check every question
for question in queries:
    query_id = question["query_id"]
    expected_ids = question.get("expected_chunk_ids", [])

    if not expected_ids:
        errors.append(f"{query_id}: No expected chunk IDs")
        continue

    for chunk_id in expected_ids:
        chunk = chunk_lookup.get(chunk_id)

        if chunk is None:
            errors.append(f"{query_id}: Chunk not found: {chunk_id}")
            continue

        if chunk.get("document") != question.get("expected_document"):
            errors.append(f"{query_id}: Document mismatch for {chunk_id}")

        if chunk.get("page") not in question.get("expected_pages", []):
            errors.append(f"{query_id}: Page mismatch for {chunk_id}")

print("-" * 55)

if errors:
    print("VALIDATION FAILED")
    for error in errors:
        print("[ERROR]", error)
else:
    print("VALIDATION PASSED!")
    print("All questions reference existing chunks.")
    print("Document and page references are correct.")

print("=" * 55)
