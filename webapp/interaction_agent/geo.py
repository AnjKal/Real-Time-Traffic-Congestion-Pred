"""Resolve a free-text Bangalore place reference onto real coordinates.

The gazetteer is built from ``bangalore_traffic_spots.csv`` -- the 100 junctions the DCRNN model,
the incident agent and the journey agent already cover -- plus a small curated list of well-known
landmarks that are common origins/destinations but are not themselves monitored junctions
(for example RV College of Engineering).

Resolution is entirely local and deterministic. It matches names, common abbreviations and
misspellings, but it never invents a coordinate: a place that is not in the gazetteer resolves to
nothing, so the caller can say "I don't know where that is" instead of routing to a guess.
"""
from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Optional

_PUNCT_RE = re.compile(r"[^a-z0-9 ]+")
_SPACE_RE = re.compile(r"\s+")

# Genuine abbreviations / joined spellings that fuzzy matching cannot recover on its own. Keys are
# normalised phrases; values are the normalised gazetteer text they stand for. Kept deliberately
# small: general spelling mistakes are handled by the fuzzy ratio, not by this table.
ABBREVIATIONS = {
    "rvce": "rv college of engineering",
    "rv college": "rv college of engineering",
    "rv clg": "rv college of engineering",
    "ecity": "electronic city",
    "e city": "electronic city",
    "itpl": "itpl",
    "kr puram": "kr puram",
    "k r puram": "kr puram",
    "rr nagar": "rajarajeshwari nagar",
    "jp nagar": "jp nagar",
    "j p nagar": "jp nagar",
    "mg road": "mg road",
    "m g road": "mg road",
    "silkboard": "silk board",
    "silkbrd": "silk board",
}

# Curated landmarks that are not monitored junctions, with real coordinates. These exist purely so
# that a well-known start or end point can be geocoded; no traffic value is ever read from here.
LANDMARKS: List[Dict[str, Any]] = [
    {"name": "RV College of Engineering", "area": "Mysore Road",
     "lat": 12.9236, "lon": 77.4987,
     "aliases": ["rvce", "rv college", "rv college of engineering", "r v college of engineering"]},
    {"name": "Kempegowda International Airport", "area": "Devanahalli",
     "lat": 13.1986, "lon": 77.7066,
     "aliases": ["kempegowda international airport", "bengaluru airport", "blr airport", "airport"]},
]

# How good a match has to be before it is offered as a candidate at all.
MIN_SCORE = 0.60


def normalize(text: str) -> str:
    """Lower-case, strip punctuation, collapse spaces and expand known abbreviations."""
    value = _PUNCT_RE.sub(" ", str(text or "").lower())
    value = _SPACE_RE.sub(" ", value).strip()
    # Longest abbreviation keys first, so "rv college" wins over "rv".
    for key in sorted(ABBREVIATIONS, key=len, reverse=True):
        if key in value:
            value = value.replace(key, ABBREVIATIONS[key])
    return _SPACE_RE.sub(" ", value).strip()


def build_entries(spots=None, landmarks: Optional[List[Dict[str, Any]]] = None):
    """Gazetteer entries from the spots CSV (if given) plus the curated landmarks.

    ``spots`` is a pandas DataFrame with ``name``/``area``/``lat``/``lon`` columns; row ``i`` maps
    to junction id ``J{i+1:03d}``, matching how the rest of the system names junctions. Passing
    ``None`` yields the landmarks only, so location resolution still works with no CSV present.
    """
    entries: List[Dict[str, Any]] = []
    if spots is not None:
        for position, (_, row) in enumerate(spots.iterrows()):
            try:
                lat = float(row["lat"])
                lon = float(row["lon"])
            except (TypeError, ValueError, KeyError):
                continue
            entries.append({
                "name": str(row.get("name") or "").strip(),
                "area": str(row.get("area") or "").strip(),
                "lat": lat, "lon": lon,
                "junction_id": "J%03d" % (position + 1), "source": "junction",
                "aliases": [],
            })
    for place in (LANDMARKS if landmarks is None else landmarks):
        entry = dict(place)
        entry.setdefault("area", "")
        entry.setdefault("junction_id", None)
        entry.setdefault("source", "landmark")
        entry.setdefault("aliases", [])
        try:
            entry["lat"] = float(entry["lat"])
            entry["lon"] = float(entry["lon"])
        except (TypeError, ValueError, KeyError):
            continue
        entries.append(entry)
    return entries


def _score(query: str, entry: Dict[str, Any]) -> float:
    """Similarity in 0..1 between a normalised query and one gazetteer entry."""
    query = normalize(query)
    if not query:
        return 0.0
    name = normalize(entry.get("name") or "")
    area = normalize(entry.get("area") or "")
    haystacks = [text for text in (name, area) if text]
    haystacks.extend(normalize(alias) for alias in entry.get("aliases") or [] if alias)
    best = 0.0
    for text in haystacks:
        if query == text:
            return 1.0
        if query in text or text in query:
            best = max(best, 0.88)
            continue
        best = max(best, difflib.SequenceMatcher(None, query, text).ratio())
    # A query made of a subset of the entry's words still counts as a strong match.
    if name:
        query_words = set(query.split())
        name_words = set(name.split())
        if query_words and query_words.issubset(name_words):
            best = max(best, 0.9)
    return best


def resolve(query: str, entries, limit: int = 5) -> List[Dict[str, Any]]:
    """Rank gazetteer entries by how well they match ``query``.

    Returns up to ``limit`` candidates above :data:`MIN_SCORE`, best first. Each candidate carries
    its name, area, coordinates, junction id (or None for a landmark), source and ``score``. An
    unusable query, or no match at all, returns an empty list -- never a fabricated place.
    """
    if not query or not str(query).strip():
        return []
    scored = []
    for entry in entries or []:
        score = _score(query, entry)
        if score >= MIN_SCORE:
            scored.append((score, entry))
    scored.sort(key=lambda item: (-item[0], str(item[1].get("name") or "")))
    results = []
    for score, entry in scored[:limit]:
        results.append({
            "name": entry.get("name"), "area": entry.get("area"),
            "lat": entry.get("lat"), "lon": entry.get("lon"),
            "junction_id": entry.get("junction_id"), "source": entry.get("source"),
            "score": round(float(score), 3),
        })
    return results
