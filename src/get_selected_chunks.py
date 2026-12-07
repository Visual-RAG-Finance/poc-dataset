import json

target_ids = [
    "2024_Apple_Annual_Report_p32_text_1",
    "2024_Walmart_Annual_Report_p6_text_3",
    "2024_Alphabet_Annual_Report_p39_text_2",
    "2024-Nvidia_Annual_Report_p139_text_1",
    "2024_Amazon_Annual_Report_p34_text_6",
    "2024_Alphabet_Annual_Report_p40_text_1",
    "2024_Walmart_Annual_Report_p40_text_3",
    "2024_Microsoft_Annual_Report_p31_text_2"
]

with open("data/chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

for target_id in target_ids:
    print("\n" + "=" * 85)

    found = False

    for chunk in chunks:
        if chunk.get("chunk_id") == target_id:
            found = True
            print("CHUNK ID:", chunk["chunk_id"])
            print("COMPANY:", chunk["company"])
            print("DOCUMENT:", chunk["document"])
            print("PAGE:", chunk["page"])
            print("CONTENT TYPE:", chunk["content_type"])
            print("\nFULL CONTENT:\n")
            print(chunk["content"])
            break

    if not found:
        print("NOT FOUND:", target_id)

