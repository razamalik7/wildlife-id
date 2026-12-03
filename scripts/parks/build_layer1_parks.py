"""Layer 1 Comprehensive Wildlife Park & Preserve Catalog Builder.

Pulls into frontend/public/parks.json:
  - All existing curated US/CA/MX National Parks & USFWS Wildlife Refuges
  - ALL US National Forests (USFS)
  - ALL ~4,654 US State Parks & Forests (paginated from Esri USA Parks / PAD-US)
  - ALL ~1,326 US County Parks & ~2,009 Regional Parks
  - Habitat-filtered Local Wildlife Sanctuaries, Reservations, Preserves & Audubon Centers
    (catches Ward Pound Ridge Reservation, wildlife sanctuaries, nature centers — skips playgrounds)
  - Flagship Mexican & Central American / Caribbean National Parks & Reserves (Corcovado, Tikal, etc.)
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PARKS_PATH = ROOT / "frontend" / "public" / "parks.json"

ESRI_URL = "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/USA_Parks/FeatureServer/0/query"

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

# Notable flagship Central American, Mexican & notable local sanctuaries
CURATED_BONUS_PARKS = [
    # Notable local wildlife sanctuaries
    {"name": "Edith G. Read Wildlife Sanctuary", "state": "NY", "country": "US", "type": "County & Regional Park", "lat": 40.9676, "lng": -73.6687},
    # Flagship Central American & Caribbean National Parks / Reserves
    {"name": "Corcovado National Park", "state": "CR", "country": "CR", "type": "Central America & Caribbean", "lat": 8.5408, "lng": -83.5706},
    {"name": "Manuel Antonio National Park", "state": "CR", "country": "CR", "type": "Central America & Caribbean", "lat": 9.3879, "lng": -84.1422},
    {"name": "Monteverde Cloud Forest Reserve", "state": "CR", "country": "CR", "type": "Central America & Caribbean", "lat": 10.3025, "lng": -84.7944},
    {"name": "Tortuguero National Park", "state": "CR", "country": "CR", "type": "Central America & Caribbean", "lat": 10.5067, "lng": -83.5030},
    {"name": "Arenal Volcano National Park", "state": "CR", "country": "CR", "type": "Central America & Caribbean", "lat": 10.4626, "lng": -84.7032},
    {"name": "Tikal National Park", "state": "GT", "country": "GT", "type": "Central America & Caribbean", "lat": 17.2220, "lng": -89.6237},
    {"name": "Cockscomb Basin Wildlife Sanctuary", "state": "BZ", "country": "BZ", "type": "Central America & Caribbean", "lat": 16.7833, "lng": -88.4667},
    {"name": "Soberania National Park", "state": "PA", "country": "PA", "type": "Central America & Caribbean", "lat": 9.1333, "lng": -79.6833},
    {"name": "Darien National Park", "state": "PA", "country": "PA", "type": "Central America & Caribbean", "lat": 7.7333, "lng": -77.5500},
    {"name": "Rio Platano Biosphere Reserve", "state": "HN", "country": "HN", "type": "Central America & Caribbean", "lat": 15.7400, "lng": -84.6700},
    {"name": "Indio Maiz Biological Reserve", "state": "NI", "country": "NI", "type": "Central America & Caribbean", "lat": 11.1500, "lng": -84.0833},
    {"name": "El Yunque National Forest", "state": "PR", "country": "US", "type": "National Forest", "lat": 18.2951, "lng": -65.7862},
    # Extra Mexican Biosphere Reserves & National Parks
    {"name": "Sian Ka'an Biosphere Reserve", "state": "QR", "country": "MX", "type": "Mexican National Park / Reserve", "lat": 19.3833, "lng": -87.7333},
    {"name": "Calakmul Biosphere Reserve", "state": "CM", "country": "MX", "type": "Mexican National Park / Reserve", "lat": 18.1054, "lng": -89.8108},
    {"name": "Ria Celestun Biosphere Reserve", "state": "YU", "country": "MX", "type": "Mexican National Park / Reserve", "lat": 20.8589, "lng": -90.3994},
    {"name": "Cabo Pulmo National Park", "state": "BS", "country": "MX", "type": "Mexican National Park / Reserve", "lat": 23.4439, "lng": -109.4253},
    {"name": "Izta-Popo Zoquiapan National Park", "state": "MX", "country": "MX", "type": "Mexican National Park / Reserve", "lat": 19.1783, "lng": -98.6417},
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


def fetch_paginated(where: str, page_size: int = 2000, max_pages: int = 4) -> list[dict]:
    all_feats = []
    for page in range(max_pages):
        params = {
            "where": where,
            "outFields": "NAME,FEATTYPE,SQMI",
            "orderByFields": "SQMI DESC",
            "returnGeometry": "false",
            "returnCentroid": "true",
            "outSR": "4326",
            "resultRecordCount": str(page_size),
            "resultOffset": str(page * page_size),
            "f": "json",
        }
        url = f"{ESRI_URL}?{urllib.parse.urlencode(params)}"
        req = urllib.request.Request(url, headers={"User-Agent": "aniML-vision/2.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.loads(r.read().decode("utf-8"))
        feats = data.get("features", [])
        all_feats.extend(feats)
        if len(feats) < page_size:
            break
    return all_feats


def main():
    with open(PARKS_PATH, "r", encoding="utf-8") as f:
        existing = json.load(f)

    # Fast spatial grid dedup (0.05 deg cells ~ 5km)
    grid_seen: dict[tuple[int, int], list[tuple[str, float, float]]] = {}
    parks: list[dict] = []

    def norm_name(s: str) -> str:
        return "".join(ch for ch in s.lower() if ch.isalnum())

    def try_add(entry: dict) -> bool:
        lat = round(float(entry["lat"]), 4)
        lng = round(float(entry["lng"]), 4)
        name = entry["name"].strip()
        if not name or len(name) < 3 or not (-180 <= lng <= 180 and -90 <= lat <= 90):
            return False
        nk = norm_name(name)
        gx, gy = int(math.floor(lat * 10)), int(math.floor(lng * 10))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ek, elat, elng in grid_seen.get((gx + dx, gy + dy), []):
                    if (nk == ek and haversine_km(lat, lng, elat, elng) < 25) or (
                        nk[:10] == ek[:10] and haversine_km(lat, lng, elat, elng) < 3.0
                    ):
                        return False
        grid_seen.setdefault((gx, gy), []).append((nk, lat, lng))
        parks.append(
            {
                "id": int(entry["id"]),
                "name": name,
                "state": (entry.get("state") or nearest_state(lat, lng))[:2].upper(),
                "country": entry.get("country", "US"),
                "type": entry.get("type", "State Park"),
                "lat": lat,
                "lng": lng,
            }
        )
        return True

    # 1. Keep all existing 2,564 parks
    for p in existing:
        try_add(p)
    next_id = max((int(p["id"]) for p in parks), default=960000) + 1
    print(f"1. Preserved {len(parks)} existing parks")

    # 2. Add curated Central American, Mexican & notable sanctuaries
    added_bonus = 0
    for bp in CURATED_BONUS_PARKS:
        next_id += 1
        if try_add({**bp, "id": next_id}):
            added_bonus += 1
    print(f"2. Added {added_bonus} curated Central America / Mexico / Sanctuary parks")

    # 3. ALL US State Parks & Forests (~4,654 total)
    state_feats = fetch_paginated("FEATTYPE='State park or forest'", page_size=2000, max_pages=3)
    added_sp = 0
    for feat in state_feats:
        attr = feat.get("attributes") or {}
        cent = feat.get("centroid") or {}
        if "x" not in cent or "y" not in cent:
            continue
        next_id += 1
        if try_add({
            "id": next_id,
            "name": attr.get("NAME", ""),
            "state": nearest_state(cent["y"], cent["x"]),
            "country": "US",
            "type": "State Park",
            "lat": cent["y"],
            "lng": cent["x"],
        }):
            added_sp += 1
    print(f"3. Added {added_sp} additional US State Parks (total: {len(parks)})")

    # 4. ALL US County Parks (~1,326) + Regional Parks (~2,009)
    for ft in ["County park", "Regional park"]:
        feats = fetch_paginated(f"FEATTYPE='{ft}'", page_size=2000, max_pages=2)
        added = 0
        for feat in feats:
            attr = feat.get("attributes") or {}
            cent = feat.get("centroid") or {}
            if "x" not in cent or "y" not in cent:
                continue
            next_id += 1
            if try_add({
                "id": next_id,
                "name": attr.get("NAME", ""),
                "state": nearest_state(cent["y"], cent["x"]),
                "country": "US",
                "type": "County & Regional Park",
                "lat": cent["y"],
                "lng": cent["x"],
            }):
                added += 1
        print(f"4. Added {added} additional {ft}s (total: {len(parks)})")

    # 5. Habitat-filtered Local Wildlife Preserves / Reservations / Sanctuaries / Audubon (skipping playgrounds!)
    wildlife_where = (
        "FEATTYPE='Local park' AND ("
        "NAME LIKE '%Reservation%' OR NAME LIKE '%Sanctuary%' OR NAME LIKE '%Wildlife%' OR "
        "NAME LIKE '%Nature Preserve%' OR NAME LIKE '%Nature Center%' OR NAME LIKE '%Nature Area%' OR "
        "NAME LIKE '%Audubon%' OR NAME LIKE '%Conservation%' OR NAME LIKE '%Forest Preserve%' OR "
        "NAME LIKE '%Wetland%' OR NAME LIKE '%Arboretum%')"
    )
    local_feats = fetch_paginated(wildlife_where, page_size=2000, max_pages=2)
    added_local = 0
    for feat in local_feats:
        attr = feat.get("attributes") or {}
        cent = feat.get("centroid") or {}
        if "x" not in cent or "y" not in cent:
            continue
        next_id += 1
        if try_add({
            "id": next_id,
            "name": attr.get("NAME", ""),
            "state": nearest_state(cent["y"], cent["x"]),
            "country": "US",
            "type": "County & Regional Park",
            "lat": cent["y"],
            "lng": cent["x"],
        }):
            added_local += 1
    print(f"5. Added {added_local} Local Wildlife Preserves / Reservations / Sanctuaries (total: {len(parks)})")

    parks.sort(key=lambda x: x["name"].lower())
    with open(PARKS_PATH, "w", encoding="utf-8") as f:
        json.dump(parks, f, separators=(",", ":"))

    size_kb = PARKS_PATH.stat().st_size / 1024
    print(f"\nDONE! Wrote {len(parks)} parks to {PARKS_PATH} ({size_kb:.1f} KB)")
    for k, v in Counter(p["type"] for p in parks).most_common():
        print(f"  {k}: {v}")
    for check in ["radnor", "ward pound", "edith", "corcovado"]:
        hits = [p["name"] for p in parks if check in p["name"].lower()]
        print(f"  Check [{check}]: {hits[:3]}")


if __name__ == "__main__":
    main()
