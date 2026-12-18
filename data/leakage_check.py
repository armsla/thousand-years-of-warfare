import json, re, random
from collections import Counter

rows = [json.loads(l) for l in open("data/processed/events.jsonl", encoding="utf-8")]
print(Counter(r["cls"] for r in rows))

checks = {
    "4-digit number": re.compile(r"\b\d{4}\b"),
    "spelled out century": re.compile(r"\b\w+(teenth|th|st|nd|rd)[- ]century\b", re.I),
    "BC/AD": re.compile(r"\b(BC|BCE|AD|CE)\b"),
}
for name, rx in checks.items():
    hits = [r for r in rows if rx.search(r["text"])]
    print(name, len(hits))
    for r in random.sample(hits, min(3, len(hits))):
        print("   ", r["year"], rx.search(r["text"]).group(0), "|", r["title"])

for r in random.sample(rows, 3):
    print("\n", r["year"], r["text"][:300])