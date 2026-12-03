"""Curate authoritative multi-biome ecosystems and empirical GeoAtlas park hotspots for all 100 species.

Syncs identical formatted JSON into both `api/species_config.json` and `frontend/public/species_config.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))

from geo_atlas import GEO_ATLAS  # noqa: E402

API_CFG_PATH = ROOT / "api" / "species_config.json"
WEB_CFG_PATH = ROOT / "frontend" / "public" / "species_config.json"

BIOME_TABLE: dict[str, tuple[str, list[str]]] = {
    "American Bison": ("meadow", ["meadow", "alpine"]),
    "American Black Bear": ("forest", ["forest", "taiga", "alpine"]),
    "Grizzly Bear": ("alpine", ["alpine", "taiga", "tundra"]),
    "Moose": ("taiga", ["taiga", "wetland", "forest"]),
    "White-tailed Deer": ("forest", ["forest", "meadow"]),
    "Mountain Lion": ("alpine", ["alpine", "forest", "arid"]),
    "Coyote": ("meadow", ["meadow", "arid", "forest"]),
    "Bobcat": ("forest", ["forest", "arid", "meadow"]),
    "Gray Wolf": ("taiga", ["taiga", "tundra", "alpine"]),
    "Raccoon": ("forest", ["forest", "wetland"]),
    "North American Beaver": ("wetland", ["wetland", "forest", "taiga"]),
    "Striped Skunk": ("meadow", ["meadow", "forest"]),
    "Virginia Opossum": ("forest", ["forest", "meadow"]),
    "Eastern Gray Squirrel": ("forest", ["forest"]),
    "Red Fox": ("meadow", ["meadow", "forest", "taiga"]),
    "Bald Eagle": ("wetland", ["wetland", "coastal", "taiga"]),
    "Red-tailed Hawk": ("meadow", ["meadow", "forest", "arid"]),
    "Great Blue Heron": ("wetland", ["wetland", "coastal"]),
    "Wild Turkey": ("forest", ["forest", "meadow"]),
    "Canada Goose": ("wetland", ["wetland", "meadow", "tundra"]),
    "American Alligator": ("wetland", ["wetland", "rainforest"]),
    "Common Box Turtle": ("forest", ["forest", "meadow"]),
    "American Crocodile": ("coastal", ["coastal", "wetland", "rainforest"]),
    "Burmese Python": ("wetland", ["wetland", "rainforest"]),
    "Green Iguana": ("rainforest", ["rainforest", "coastal"]),
    "Argentine Black and White Tegu": ("rainforest", ["rainforest", "wetland"]),
    "Cane Toad": ("rainforest", ["rainforest", "wetland"]),
    "European Starling": ("meadow", ["meadow", "forest"]),
    "House Sparrow": ("meadow", ["meadow", "forest"]),
    "Rock Pigeon": ("meadow", ["meadow", "coastal"]),
    "Monk Parakeet": ("rainforest", ["rainforest", "meadow"]),
    "Wild Boar": ("forest", ["forest", "wetland", "meadow"]),
    "Nutria": ("wetland", ["wetland"]),
    "Elk": ("alpine", ["alpine", "taiga", "meadow"]),
    "Pronghorn": ("meadow", ["meadow", "arid"]),
    "Northern Cardinal": ("forest", ["forest", "meadow"]),
    "American Bullfrog": ("wetland", ["wetland"]),
    "Gila Monster": ("arid", ["arid"]),
    "Nine-banded Armadillo": ("forest", ["forest", "meadow", "rainforest"]),
    "Bighorn Sheep": ("alpine", ["alpine", "arid"]),
    "North American River Otter": ("wetland", ["wetland", "coastal", "taiga"]),
    "Polar Bear": ("tundra", ["tundra", "coastal"]),
    "Arctic Fox": ("tundra", ["tundra"]),
    "Caribou": ("tundra", ["tundra", "taiga"]),
    "Thinhorn Sheep": ("alpine", ["alpine", "tundra"]),
    "Muskox": ("tundra", ["tundra"]),
    "Wolverine": ("taiga", ["taiga", "tundra", "alpine"]),
    "Spotted Salamander": ("forest", ["forest", "wetland"]),
    "Eastern Newt": ("wetland", ["wetland", "forest"]),
    "Eastern Hellbender": ("wetland", ["wetland", "forest"]),
    "Snowy Owl": ("tundra", ["tundra", "coastal", "meadow"]),
    "Peregrine Falcon": ("coastal", ["coastal", "alpine", "arid"]),
    "Barn Owl": ("meadow", ["meadow", "arid"]),
    "Ring-necked Pheasant": ("meadow", ["meadow"]),
    "Mute Swan": ("wetland", ["wetland", "coastal"]),
    "Brown Anole": ("rainforest", ["rainforest", "forest"]),
    "Nile Monitor": ("wetland", ["wetland", "rainforest"]),
    "Axis Deer": ("meadow", ["meadow", "forest"]),
    "Blue Jay": ("forest", ["forest"]),
    "Harbor Seal": ("coastal", ["coastal"]),
    "California Sea Lion": ("coastal", ["coastal"]),
    "Walrus": ("coastal", ["coastal", "tundra"]),
    "Northern Elephant Seal": ("coastal", ["coastal"]),
    "Great Horned Owl": ("forest", ["forest", "meadow", "arid"]),
    "Veiled Chameleon": ("rainforest", ["rainforest", "forest"]),
    "Tokay Gecko": ("rainforest", ["rainforest", "forest"]),
    "Eastern Chipmunk": ("forest", ["forest"]),
    "Osprey": ("wetland", ["wetland", "coastal"]),
    "Brown Pelican": ("coastal", ["coastal"]),
    "Western Diamondback Rattlesnake": ("arid", ["arid", "meadow"]),
    "Common Garter Snake": ("meadow", ["meadow", "wetland", "forest"]),
    "Eastern Copperhead": ("forest", ["forest"]),
    "Domestic Cat": ("meadow", ["meadow", "forest"]),
    "Domestic Dog": ("meadow", ["meadow", "forest"]),
    "Common Snapping Turtle": ("wetland", ["wetland"]),
    "Painted Turtle": ("wetland", ["wetland"]),
    "Eastern Cottontail": ("meadow", ["meadow", "forest"]),
    "American Mink": ("wetland", ["wetland", "forest", "taiga"]),
    "Black-tailed Prairie Dog": ("meadow", ["meadow"]),
    "North American Porcupine": ("forest", ["forest", "taiga"]),
    "Jaguar": ("rainforest", ["rainforest", "arid"]),
    "Eastern Fox Squirrel": ("forest", ["forest", "meadow"]),
    "American Red Squirrel": ("taiga", ["taiga", "forest"]),
    "Groundhog": ("meadow", ["meadow", "forest"]),
    "Yellow-bellied Marmot": ("alpine", ["alpine"]),
    "Desert Tortoise": ("arid", ["arid"]),
    "Rhesus Macaque": ("rainforest", ["rainforest", "wetland"]),
    "American Badger": ("meadow", ["meadow", "arid"]),
    "American Marten": ("taiga", ["taiga", "alpine"]),
    "Ocelot": ("rainforest", ["rainforest", "arid"]),
    "Gemsbok": ("arid", ["arid"]),
    "Gray Fox": ("forest", ["forest", "arid"]),
    "Black-footed Ferret": ("meadow", ["meadow"]),
    "Sea Otter": ("coastal", ["coastal"]),
    "American Flamingo": ("coastal", ["coastal", "wetland", "rainforest"]),
    "Green Anole": ("forest", ["forest", "rainforest", "wetland"]),
    "Whooping Crane": ("wetland", ["wetland", "coastal"]),
    "Mountain Goat": ("alpine", ["alpine"]),
    "Snowshoe Hare": ("taiga", ["taiga", "forest"]),
    "Mallard": ("wetland", ["wetland"]),
}

EXPLICIT_HOTSPOTS: dict[str, list[str]] = {
    "American Bison": [
        "Yellowstone National Park, WY",
        "Badlands National Park, SD",
        "Theodore Roosevelt National Park, ND",
    ],
    "Coyote": [
        "Yellowstone National Park, WY",
        "Great Smoky Mountains National Park, TN",
        "Joshua Tree National Park, CA",
    ],
    "Walrus": [
        "Togiak National Wildlife Refuge, AK",
        "Cape Krusenstern National Monument, AK",
        "Bering Land Bridge National Preserve, AK",
    ],
}

PLACEHOLDER_FRAGMENTS = ("natural reserves", "suburban areas", "everywhere in")
PREFERRED_PARK_TYPES = (
    "national park",
    "canadian national park",
    "wildlife refuge",
    "national forest",
    "state park",
)


def _format_hotspot(park: dict) -> str:
    name = park["name"]
    if name.endswith(" NP"):
        name = f"{name[:-3]} National Park"
    state = park.get("state") or park.get("country") or "US"
    return f"{name}, {state}"


def _pick_empirical_hotspots(taxon_id: int | None) -> list[str]:
    if not taxon_id or not GEO_ATLAS.ready:
        return []
    res = GEO_ATLAS.get_parks_for_species(taxon_id, month=None)
    parks = res.get("results", [])
    if not parks:
        return []

    def type_rank(p: dict) -> int:
        pt = str(p.get("type", "")).lower()
        for idx, pref in enumerate(PREFERRED_PARK_TYPES):
            if pref in pt:
                return idx
        return len(PREFERRED_PARK_TYPES)

    # Prefer flagship park types from distinct states/regions
    ordered = sorted(
        parks[:80],
        key=lambda p: (type_rank(p), -p.get("observationCount", 0)),
    )
    chosen: list[str] = []
    seen_states: set[str] = set()
    for p in ordered:
        st = p.get("state", "")
        label = _format_hotspot(p)
        if st not in seen_states and label not in chosen:
            chosen.append(label)
            if st:
                seen_states.add(st)
        if len(chosen) == 3:
            break

    if len(chosen) < 3:
        for p in ordered:
            label = _format_hotspot(p)
            if label not in chosen:
                chosen.append(label)
            if len(chosen) == 3:
                break

    return chosen


def main() -> None:
    cfg = json.loads(API_CFG_PATH.read_text(encoding="utf-8"))
    cfg_names = {s["name"] for s in cfg}
    missing = cfg_names - set(BIOME_TABLE.keys())
    extra = set(BIOME_TABLE.keys()) - cfg_names
    if missing or extra:
        raise RuntimeError(f"BIOME_TABLE mismatch: missing={missing}, extra={extra}")

    replaced_count = 0
    for sp in cfg:
        name = sp["name"]
        primary, multi = BIOME_TABLE[name]
        sp["ecosystem"] = primary
        sp["ecosystems"] = list(multi)

        if name in EXPLICIT_HOTSPOTS:
            sp["hotspots"] = list(EXPLICIT_HOTSPOTS[name])
            replaced_count += 1
            continue

        cur_hs = sp.get("hotspots") or []
        needs_replace = not cur_hs or any(
            frag in h.lower() for h in cur_hs for frag in PLACEHOLDER_FRAGMENTS
        )
        if needs_replace:
            tid = sp.get("taxonomy", {}).get("taxon_id")
            empirical = _pick_empirical_hotspots(tid)
            if empirical:
                sp["hotspots"] = empirical
                replaced_count += 1

    payload = json.dumps(cfg, indent=4, ensure_ascii=False) + "\n"
    API_CFG_PATH.write_text(payload, encoding="utf-8")
    WEB_CFG_PATH.write_text(payload, encoding="utf-8")
    print(f"Curated {len(cfg)} species ({replaced_count} hotspot lists updated) and synced both JSON configs.")


if __name__ == "__main__":
    main()
