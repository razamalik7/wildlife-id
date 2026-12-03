"""Expand frontend/public/parks.json from 249 parks to 2,000+ North American protected areas.

Sources (all public, official, zero API keys):
  1. Existing 249 curated parks in frontend/public/parks.json (preserved verbatim with IDs)
  2. Official NPS Units (National Parks, Monuments, Seashores, Preserves, Recreation Areas)
  3. Official USFWS National Wildlife Refuges (FWSInterest_Simplified_Authoritative)
  4. Esri USA Parks (PAD-US derived State Parks, Regional Parks, County Preserves, >= 1.5 sq mi)
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PARKS_PATH = ROOT / "frontend" / "public" / "parks.json"

# Approximate US state centroids for fallback state tagging when a FeatureServer omits STATE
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
    best_code = "US"
    best_d = 1e9
    for code, slat, slng in STATE_CENTROIDS:
        d = haversine_km(lat, lng, slat, slng)
        if d < best_d:
            best_d = d
            best_code = code
    return best_code


def fetch_arcgis(base_url: str, params: dict) -> list[dict]:
    url = f"{base_url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": "aniML-vision/2.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        data = json.loads(r.read().decode("utf-8"))
    if "error" in data:
        print(f"ArcGIS error for {base_url}: {data['error']}")
        return []
    return data.get("features", [])


def norm_key(name: str) -> str:
    s = name.lower()
    for tok in [
        "national park", "np", "national wildlife refuge", "nwr",
        "state park", "sp", "national monument", "nm",
        "county park", "regional park", "nature preserve", "and preserve",
    ]:
        s = s.replace(tok, "")
    return "".join(ch for ch in s if ch.isalnum())


def main():
    with open(PARKS_PATH, "r", encoding="utf-8") as f:
        existing = json.load(f)

    parks: list[dict] = []
    seen_keys: list[tuple[str, float, float]] = []

    def try_add(entry: dict) -> bool:
        lat = round(float(entry["lat"]), 4)
        lng = round(float(entry["lng"]), 4)
        if not (-180 <= lng <= 180 and -90 <= lat <= 90):
            return False
        name = entry["name"].strip()
        if not name or len(name) < 3:
            return False
        nk = norm_key(name)
        for ek, elat, elng in seen_keys:
            if (nk == ek and haversine_km(lat, lng, elat, elng) < 35) or (
                haversine_km(lat, lng, elat, elng) < 2.5 and nk[:6] == ek[:6]
            ):
                return False
        seen_keys.append((nk, lat, lng))
        parks.append(
            {
                "id": int(entry["id"]),
                "name": name,
                "state": (entry.get("state") or nearest_state(lat, lng))[:2].upper(),
                "country": entry.get("country", "US"),
                "type": entry.get("type", "Park"),
                "lat": lat,
                "lng": lng,
            }
        )
        return True

    # 1. Keep all existing 249 curated parks verbatim
    next_id = 900000
    for p in existing:
        pname = p["name"]
        ptype = (
            "National Park"
            if pname.endswith("NP") or "National Park" in pname
            else "Wildlife Refuge"
            if "Refuge" in pname or "NWR" in pname
            else "State Park"
            if "State" in pname or "SP" in pname
            else "Protected Area"
        )
        try_add({**p, "type": ptype})
    print(f"1. Loaded {len(parks)} existing curated parks")

    # 2. Official NPS Units (National Monuments, Seashores, Preserves, Lakeshores, Recreation Areas)
    nps_url = "https://services1.arcgis.com/fBc8EJBxQRMcHlei/arcgis/rest/services/NPS_Land_Resources_Division_Boundary_and_Tract_Data_Service/FeatureServer/2/query"
    nps_feats = fetch_arcgis(
        nps_url,
        {
            "where": "UNIT_TYPE IN ('National Park','National Preserve','National Monument','National Seashore','National Lakeshore','National Recreation Area','National River','National Wildlife Refuge')",
            "outFields": "UNIT_NAME,STATE,UNIT_TYPE",
            "returnGeometry": "false",
            "returnCentroid": "true",
            "outSR": "4326",
            "resultRecordCount": "500",
            "f": "json",
        },
    )
    added_nps = 0
    for feat in nps_feats:
        attr = feat.get("attributes") or {}
        cent = feat.get("centroid") or {}
        if "x" not in cent or "y" not in cent:
            continue
        next_id += 1
        if try_add(
            {
                "id": next_id,
                "name": attr.get("UNIT_NAME", ""),
                "state": (attr.get("STATE") or "")[:2],
                "country": "US",
                "type": attr.get("UNIT_TYPE") or "National Park",
                "lat": cent["y"],
                "lng": cent["x"],
            }
        ):
            added_nps += 1
    print(f"2. Added {added_nps} NPS Units (total: {len(parks)})")

    # 3. Official USFWS National Wildlife Refuges
    fws_url = "https://services.arcgis.com/QVENGdaPbd4LUkLV/arcgis/rest/services/FWSInterest_Simplified_Authoritative/FeatureServer/0/query"
    fws_feats = fetch_arcgis(
        fws_url,
        {
            "where": "RSL_TYPE='NWR' AND SUM_GISACRES >= 500",
            "outFields": "ORGNAME,RSL_TYPE,SUM_GISACRES",
            "orderByFields": "SUM_GISACRES DESC",
            "returnGeometry": "false",
            "returnCentroid": "true",
            "outSR": "4326",
            "resultRecordCount": "600",
            "f": "json",
        },
    )
    added_fws = 0
    for feat in fws_feats:
        attr = feat.get("attributes") or {}
        cent = feat.get("centroid") or {}
        if "x" not in cent or "y" not in cent:
            continue
        raw_name = (attr.get("ORGNAME") or "").strip().title()
        if not raw_name:
            continue
        raw_name = raw_name.replace("Nwr", "NWR").replace("Of", "of").replace("The", "the")
        next_id += 1
        if try_add(
            {
                "id": next_id,
                "name": raw_name,
                "state": nearest_state(cent["y"], cent["x"]),
                "country": "US",
                "type": "Wildlife Refuge",
                "lat": cent["y"],
                "lng": cent["x"],
            }
        ):
            added_fws += 1
    print(f"3. Added {added_fws} USFWS National Wildlife Refuges (total: {len(parks)})")

    # 4. Esri USA Parks (PAD-US derived State Parks, Regional Parks, County Preserves)
    esri_url = "https://services.arcgis.com/P3ePLMYs2RVChkJx/arcgis/rest/services/USA_Parks/FeatureServer/0/query"
    for feattype, label, min_sqmi, limit in [
        ("State park or forest", "State Park", 1.2, 1200),
        ("Regional park", "Regional Park", 0.5, 450),
        ("County park", "County Preserve", 0.5, 450),
    ]:
        feats = fetch_arcgis(
            esri_url,
            {
                "where": f"FEATTYPE='{feattype}' AND SQMI >= {min_sqmi}",
                "outFields": "NAME,FEATTYPE,SQMI",
                "orderByFields": "SQMI DESC",
                "returnGeometry": "false",
                "returnCentroid": "true",
                "outSR": "4326",
                "resultRecordCount": str(limit),
                "f": "json",
            },
        )
        added_cat = 0
        for feat in feats:
            attr = feat.get("attributes") or {}
            cent = feat.get("centroid") or {}
            if "x" not in cent or "y" not in cent:
                continue
            pname = (attr.get("NAME") or "").strip()
            if not pname:
                continue
            next_id += 1
            if try_add(
                {
                    "id": next_id,
                    "name": pname,
                    "state": nearest_state(cent["y"], cent["x"]),
                    "country": "US",
                    "type": label,
                    "lat": cent["y"],
                    "lng": cent["x"],
                }
            ):
                added_cat += 1
        print(f"4. Added {added_cat} {label}s (total: {len(parks)})")

    # Sort cleanly: existing curated NPs first or alphabetically
    parks.sort(key=lambda x: x["name"].lower())

    with open(PARKS_PATH, "w", encoding="utf-8") as f:
        json.dump(parks, f, indent=2)

    print(f"\nDONE! Wrote {len(parks)} protected areas to {PARKS_PATH}")


if __name__ == "__main__":
    main()
