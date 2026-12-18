import json, time
from pathlib import Path
import requests

RAW = Path(__file__).parent / "raw"
OUT = RAW / "texts.json"
API = "https://en.wikipedia.org/w/api.php"
HEADERS = {"User-Agent": "historical-year-predictor"}
KEEP = {"battle", "treaty", "siege", "coup", "massacre"}

def load_events():
    events = {}
    for f in RAW.glob("*_*_*.json"):
        cls = f.stem.split("_")[0]
        if cls not in KEEP:
            continue
        for r in json.loads(f.read_text()):
            d = r["date"]["value"]
            year = -int(d[1:5]) if d.startswith("-") else int(d[:4])
            if not 1000 <= year <= 2026:
                continue
            e = events.setdefault(r["event"]["value"],
                                  {"title": r["title"]["value"], "cls": cls, "years": set()})
            e["years"].add(year)
    return events

def fetch_batch(titles):
    q = get({
        "action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
        "exlimit": "max", "redirects": 1, "format": "json", "formatversion": 2,
        "titles": "|".join(titles)})["query"]
    alias = {n["from"]: n["to"] for n in q.get("normalized", [])}
    alias.update({n["from"]: n["to"] for n in q.get("redirects", [])})
    pages = {p["title"]: p.get("extract", "") for p in q["pages"]}
    out = {}
    for t in titles:
        final = alias.get(t, t)
        out[t] = pages.get(alias.get(final, final), "")
    return out


def get(params):
    for attempt in range(6):
        r = requests.get(API, headers=HEADERS, timeout=30, params=params)
        if r.status_code == 429:
            wait = int(r.headers.get("Retry-After", 10 * (attempt + 1)))
            print(f"rate limited, waiting {wait}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError("still rate limited after retries")

if __name__ == "__main__":
    events = load_events()
    texts = json.loads(OUT.read_text()) if OUT.exists() else {}
    todo = [e["title"] for e in events.values() if e["title"] not in texts]
    print(f"{len(events)} events, {len(todo)} to fetch")
    for i in range(0, len(todo), 20):
        texts.update(fetch_batch(todo[i:i + 20]))
        OUT.write_text(json.dumps(texts))
        print(f"{min(i + 20, len(todo))}/{len(todo)}")
        time.sleep(1.5)