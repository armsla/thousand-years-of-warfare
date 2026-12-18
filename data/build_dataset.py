import json
from masking import mask
from pathlib import Path
from fetch_text import load_events, OUT

PROCESSED = Path(__file__).parent / "processed"
PROCESSED.mkdir(exist_ok=True)

events = load_events()
texts = json.loads(OUT.read_text())
kept, dropped = [], {"ambiguous_year": 0, "no_text": 0, "disambiguation": 0}

for e in events.values():
    text = texts.get(e["title"], "")
    if len(e["years"]) != 1:
        dropped["ambiguous_year"] += 1
    elif len(text) < 100:
        dropped["no_text"] += 1
    elif "may refer to" in text:
        dropped["disambiguation"] += 1
    else:
        kept.append({"title": e["title"], "cls": e["cls"],
                     "year": next(iter(e["years"])), "text": mask(text)})

with open(PROCESSED / "events.jsonl", "w", encoding="utf-8") as f:
    for row in kept:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print(f"kept {len(kept)}, dropped {dropped}")