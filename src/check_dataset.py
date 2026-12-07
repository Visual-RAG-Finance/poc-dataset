import json
from pathlib import Path
from collections import Counter

PROJECT_DIR = Path(__file__).resolve().parent.parent
CHUNKS_FILE = PROJECT_DIR / "data" / "chunks.json"

with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print("=" * 60)
print("SCRUM-202 DATASET VALIDATION")
print("=" * 60)

print(f"\nTotal chunks: {len(chunks)}")

# 1. Count chunks by company
print("\n1. CHUNKS BY COMPANY")
company_counts = Counter(c.get("company", "Unknown") for c in chunks)

for company, count in company_counts.items():
    print(f"  {company}: {count}")

# 2. Count by content type
print("\n2. CHUNKS BY CONTENT TYPE")
type_counts = Counter(c.get("content_type", "Unknown") for c in chunks)

for content_type, count in type_counts.items():
    print(f"  {content_type}: {count}")

# 3. Check empty chunks
empty_chunks = [
    c for c in chunks
    if not str(c.get("content", "")).strip()
]

print(f"\n3. EMPTY CHUNKS: {len(empty_chunks)}")

# 4. Check missing metadata
required_fields = [
    "chunk_id",
    "company",
    "document",
    "page",
    "content_type",
    "content"
]

missing = []

for chunk in chunks:
    absent = [field for field in required_fields if field not in chunk]
    if absent:
        missing.append((chunk.get("chunk_id", "Unknown"), absent))

print(f"\n4. CHUNKS WITH MISSING FIELDS: {len(missing)}")

# 5. Check duplicate IDs
ids = [c.get("chunk_id") for c in chunks]
duplicate_ids = [
    chunk_id for chunk_id, count in Counter(ids).items()
    if count > 1
]

print(f"\n5. DUPLICATE CHUNK IDs: {len(duplicate_ids)}")

# 6. Search required terms
print("\n6. REQUIRED FINANCIAL TERMS")

terms = ["4,200", "(1,240)", "10-K", "FY2024"]

for term in terms:
    matches = [
        c for c in chunks
        if term.lower() in str(c.get("content", "")).lower()
    ]

    print(f"\n  Search: {term}")
    print(f"  Matches: {len(matches)}")

    for chunk in matches[:5]:
        content = str(chunk.get("content", ""))
        position = content.lower().find(term.lower())

        start = max(0, position - 100)
        end = min(len(content), position + len(term) + 150)

        print(f"    Company: {chunk.get('company')}")
        print(f"    Document: {chunk.get('document')}")
        print(f"    Page: {chunk.get('page')}")
        print(f"    Chunk ID: {chunk.get('chunk_id')}")
        print(f"    Text: {content[start:end].replace(chr(10), ' ')}")

# 7. Final summary
print("\n" + "=" * 60)
print("VALIDATION SUMMARY")
print("=" * 60)
print(f"Total chunks: {len(chunks)}")
print(f"Empty chunks: {len(empty_chunks)}")
print(f"Missing metadata: {len(missing)}")
print(f"Duplicate IDs: {len(duplicate_ids)}")
print("\nValidation completed.")
