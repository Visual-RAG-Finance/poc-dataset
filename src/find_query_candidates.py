import json

with open("data/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

search_terms = [
    "total revenue",
    "net income",
    "operating income",
    "total assets",
    "operating cash flow",
    "capital expenditures",
    "10-K",
    "fiscal 2024"
]

print("=" * 75)
print("FINANCIAL INFORMATION CANDIDATES")
print("=" * 75)

for term in search_terms:
    print(f"\n\n{'=' * 75}")
    print(f"SEARCH TERM: {term}")
    print("=" * 75)

    companies_found = set()

    for chunk in chunks:
        company = chunk.get("company", "Unknown")
        content = str(chunk.get("content", ""))

        if term.lower() not in content.lower():
            continue

        if company in companies_found:
            continue

        companies_found.add(company)

        print(f"\nCompany: {company}")
        print(f"Document: {chunk.get('document')}")
        print(f"Page: {chunk.get('page')}")
        print(f"Chunk ID: {chunk.get('chunk_id')}")
        print(f"Content type: {chunk.get('content_type')}")
        print("Content:")
        print(content[:700].replace("\n", " "))
        print("-" * 75)

