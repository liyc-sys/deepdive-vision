from datasets import load_dataset
import json
from collections import Counter
data_path = "/workspace/ocr_document_data/baolicheng/benchmark_download/hle/data"

dataset = load_dataset(data_path, split="test").to_dict() 

lines = [dict(zip(dataset.keys(), values)) for values in zip(*dataset.values())]

cnt = Counter()

cnt2 = Counter()

items = []

for obj in lines:
    if not obj["image"]:
        continue

    items.append({
        "question": obj["question"],
        "answer": obj["answer"],
        "raw_subject": obj["raw_subject"],
        "category": obj["category"]
    })
    cnt[obj["category"]] += 1
    cnt2[obj["raw_subject"]] += 1

print(cnt)
print(cnt2)

with open("hle_vl.jsonl", "w", encoding=" utf-8") as f2:
    for line in items:
        f2.write(json.dumps(line, ensure_ascii=False) + "\n")