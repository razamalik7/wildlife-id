"""Add US National Forests and normalize clean park categories in frontend/public/parks.json."""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PARKS_PATH = ROOT / "frontend" / "public" / "parks.json"

STATE_CENTROIDS = [
    ("AL", 32.81, -86.79), ("AK", 64.20, -149.49), ("AZ", 34.05, -111.09),
    ("AR", 34.97, -92.37), ("CA", 36.78, -119.42), ("CO", 39.55, -105.78),
    ("CT", 41.60, -73.09), ("DE", 38.91, -75.53), ("FL", 27.66, -81.52),
    ("GA", 32.17, -82.90), ("HI", 19.90, -155.58), ("ID", 44.07, -114.74),
    ("IL", 40.63, -89.40), ("IN", 40.27, -86.13), ("IA", 41.88, -93.10),
    ("KS", 39.01, -98.48), ("KY", 37.84, -84.27), ("LA", 30.98, -91.96),
    ("ME", 45.25, -69.45), ("MD", 39.05, -76.64), ("MA", 42.41, -71.38),
    ("MI", 44.31, -85.60), ("MN", 46.73, -94.69), ("MS", 32.35, -89.40),
    ("MO", 37.96, -91.83), ("MT", 46.88, -110.36), ("NE", 41.49, -99.90),
    ("NV", 38.80, -116.42), ("NH", 43.19, -71.57), ("NJ", 40.06, -74.41),
    ("NM", 34.52, -105.87), ("NY", 43.30, -74.22), ("NC", 35.76, -79.02),
    ("ND", 47.55, -101.00), ("OH", 40.42, -82.91), ("OK", 35.47, -97.52),
    ("OR", 43.80, -120.55), ("PA", 41.20, -77.19), ("RI", 41.58, -71.48),
    ("SC", 33.84, -81.16), ("SD", 43.97, -99.90), ("TN", 35.52, -86.58),
    ("TX", 31.97, -99.90), ("UT", 39.32, -111.09), ("VT", 44.56, -72.58),
    ("VA", 37.43, -78.66), ("WA", 47.75, -120.74), ("WV", 38.60, -80.45),
    ("WI", 43.78, -88.79), ("WY", 43.08, -107.29), ("DC", 38.91, -77.04),
]


def haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlng / 2) ** 2
    )
    return r * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def nearest_state(lat: float, lng: float) -> str:
    return min(STATE_CENTROIDS, key=lambda s: haversine_km(lat, lng, s[1], s[2]))[0]


def classify_park(p: dict) -> str:
    country = (p.get("country") or "US").upper()
    name = p.get("name", "")
    nl = name.lower()
    raw_type = (p.get("type") or "").lower()

    if country == "MX":
        return "Mexican National Park / Reserve"
    if country == "CA":
        if "national" in nl or name.endswith("NP") or "national park" in raw_type:
            return "Canadian National Park"
        return "Canadian Provincial / Wild Park"

    # US parks
    if "national forest" in nl or "national grassland" in nl or "national forest" in raw_type:
        return "National Forest"
    if name.endswith("NP") or "national park" in nl or raw_type == "national park":
        return "National Park"
    if "wildlife refuge" in nl or "nwr" in nl or "wildlife refuge" in raw_type:
        return "Wildlife Refuge"
    if any(
        k in nl
        for k in [
            "national monument",
            "national seashore",
            "national lakeshore",
            "national preserve",
            "national recreation area",
            "national river",
            "wilderness",
        ]
    ):
        return "National Monument & Preserve"
    if "state park" in nl or "state forest" in nl or "state" in raw_type or name.endswith("SP"):
        return "State Park"
    if "county" in nl or "county" in raw_type or "regional" in nl or "regional" in raw_type:
        return "County & Regional Park"
    return "County & Regional Park"


def main():
    with open(PARKS_PATH, "r", encoding="utf-8") as f:
        parks = json.load(f)

    # Fetch US National Forests from Esri USA Parks
    esri_url = "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/USA_Parks/FeatureServer/0/query"
    params = {
        "where": "FEATTYPE='National park or forest' AND NAME LIKE '%National Forest%'",
        "outFields": "NAME,SQMI",
        "orderByFields": "SQMI DESC",
        "returnGeometry": "false",
        "returnCentroid": "true",
        "outSR": "4326",
        "resultRecordCount": "300",
        "f": "json",
    }
    req = urllib.request.Request(
        f"{esri_url}?{urllib.parse.urlencode(params)}",
        headers={"User-Agent": "aniML-vision/2.0"},
    )
    existing_names = {p["name"].lower() for p in parks}
    next_id = max((int(p["id"]) for p in parks), default=950000) + 1
    added_nf = 0
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            feats = json.loads(r.read().decode("utf-8")).get("features", [])
        seen_nf: set[str] = set()
        for feat in feats:
            attr = feat.get("attributes") or {}
            cent = feat.get("centroid") or {}
            name = (attr.get("NAME") or "").strip()
            if not name or "x" not in cent or "y" not in cent:
                continue
            nl = name.lower()
            if nl in existing_names or nl in seen_nf:
                continue
            seen_nf.add(nl)
            parks.append(
                {
                    "id": next_id,
                    "name": name,
                    "state": nearest_state(cent["y"], cent["x"]),
                    "country": "US",
                    "type": "National Forest",
                    "lat": round(float(cent["y"]), 4),
                    "lng": round(float(cent["x"]), 4),
                }
            )
            next_id += 1
            added_nf += 1
    except Exception as e:
        print("Warning fetching National Forests:", e)

    # Normalize every park's `type`
    for p in parks:
        p["type"] = classify_park(p)

    parks.sort(key=lambda x: x["name"].lower())
    with open(PARKS_PATH, "w", encoding="utf-8") as f:
        json.dump(parks, f, indent=2)

    print(f"Added {added_nf} US National Forests. Total parks: {len(parks)}")
    print("Breakdown by type:")
    for k, v in Counter(p["type"] for p in parks).most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
