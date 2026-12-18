import json, time
from pathlib import Path
import requests

ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {"User-Agent": "historical-year-predictor"}
RAW = Path("data/raw")
RAW.mkdir(parents=True, exist_ok=True)

CLASSES = {
    "battle": "Q178561",
    "treaty": "Q131569",
    "siege": "Q188055",
    "coup": "Q45382",
    "massacre": "Q3199915",
}

QUERY = """
SELECT ?event ?date ?prec ?title WHERE {{
  ?event wdt:P31 wd:{cls} .
  ?event p:P585/psv:P585 ?node .
  ?node wikibase:timeValue ?date ; wikibase:timePrecision ?prec .
  FILTER(?prec >= 9)
  FILTER(?date >= "{start}"^^xsd:dateTime && ?date < "{end}"^^xsd:dateTime)
  ?article schema:about ?event ;
           schema:isPartOf <https://en.wikipedia.org/> ;
           schema:name ?title .
}}
"""

def fmt(year: int) -> str:
    return f"{'-' if year < 0 else ''}{abs(year):04d}-01-01T00:00:00Z"

def run_query(cls_id, y0, y1, retries=3):
    q = QUERY.format(cls=cls_id, start=fmt(y0), end=fmt(y1))
    for attempt in range(retries):
        try:
            r = requests.get(ENDPOINT, params={"query": q, "format": "json"},
                             headers=HEADERS, timeout=70)
            if r.status_code == 429:
                time.sleep(int(r.headers.get("Retry-After", 30)))
                continue
            r.raise_for_status()
            return r.json()["results"]["bindings"]
        except (requests.Timeout, requests.HTTPError):
            time.sleep(2 ** attempt)
    return None

def fetch_slice(name, cls_id, y0, y1):
    cache = RAW / f"{name}_{y0}_{y1}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    rows = run_query(cls_id, y0, y1)
    if rows is None:
        if y1 - y0 <= 1:
            print(f"giving up on {name} {y0}-{y1}")
            return []
        mid = (y0 + y1) // 2
        print(f"splitting {name} {y0}-{y1}")
        return fetch_slice(name, cls_id, y0, mid) + fetch_slice(name, cls_id, mid, y1)
    cache.write_text(json.dumps(rows))
    time.sleep(1)
    return rows

BOUNDS = [1000, 1500, 1700, 1800, 1900, 1950, 2000, 2026]

if __name__ == "__main__":
    for name, cls_id in CLASSES.items():
        total = 0
        for y0, y1 in zip(BOUNDS, BOUNDS[1:]):
            total += len(fetch_slice(name, cls_id, y0, y1))
        print(f"{name}: {total} rows")