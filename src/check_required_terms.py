import json
import re
from pathlib import Path

chunks_file = Path("data/chunks.json")

with open(chunks_file, "r", encoding="utf-8") as f:
    chunks = json.load(f)

patterns = {
    "Exact 4,200": r"(?<![\d,])4,200(?!\d)",
    "Exact (1,240)": r"\(\s*1\s*,\s*240\s*\)",
    "10-K": r"10\s*-\s*K",
    "FY2024 / fiscal 2024": r"\bFY\s*2024\b|\bfiscal\s+(?:year\s+)?2024\b|\b2024\s+fiscal\s+year\b"
}

for label, pattern in patterns.items():
    print("\n" + "=" * 60)
    print(label)
    print("=" * 60)

    matches = []

    for chunk in chunks:
        content = str(chunk.get("content", ""))
        found = list(re.finditer(pattern, content, re.IGNORECASE))

        for match in found:
            start = max(0, match.start() - 100)
            end = min(len(content), match.end() + 150)

            matches.append(chunk)

            print(f"\nCompany: {chunk.get('company')}")
            print(f"Document: {chunk.get('document')}")
            print(f"Page: {chunk.get('page')}")
            print(f"Chunk ID: {chunk.get('chunk_id')}")
            print(f"Matched text: {match.group()}")
            print(f"Context: {content[start:end].replace(chr(10), ' ')}")

    print(f"\nTotal matches: {len(matches)}")
