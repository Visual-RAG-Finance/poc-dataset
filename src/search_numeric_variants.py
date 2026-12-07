import json
import re
from pathlib import Path

with open("data/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

patterns = [
    r"1\s*,\s*240",
    r"1\s*240",
    r"\(\s*1\s*,\s*240\s*\)",
    r"-\s*1\s*,\s*240",
    r"1[,\s]+240"
]

for pattern in patterns:
    print("\n" + "=" * 60)
    print("Pattern:", pattern)
    print("=" * 60)

    found = 0

    for chunk in chunks:
        content = str(chunk.get("content", ""))

        for match in re.finditer(pattern, content):
            found += 1
            start = max(0, match.start() - 100)
            end = min(len(content), match.end() + 150)

            print("\nCompany:", chunk.get("company"))
            print("Page:", chunk.get("page"))
            print("Chunk:", chunk.get("chunk_id"))
            print("Context:", content[start:end].replace("\n", " "))

    print("\nTotal matches:", found)
