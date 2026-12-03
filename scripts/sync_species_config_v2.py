"""Enrich frontend/public/species_config.json and api/species_config.json
with authoritative ITIS/GBIF 6-rank taxonomy & descriptions from expansion/taxonomy_v2.json.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAX_V2_PATH = ROOT / "expansion" / "taxonomy_v2.json"
FRONTEND_CFG = ROOT / "frontend" / "public" / "species_config.json"
API_CFG = ROOT / "api" / "species_config.json"


def main():
    with open(TAX_V2_PATH, "r", encoding="utf-8") as f:
        tax_v2 = json.load(f)

    # Index taxonomy_v2 species by lowercased common name and scientific name
    by_name: dict[str, dict] = {}
    by_sci: dict[str, dict] = {}
    by_tid: dict[int, dict] = {}

    species_list = tax_v2.get("species") or []
    for sp in species_list:
        cname = (sp.get("common_name") or sp.get("name") or "").strip().lower()
        sname = (sp.get("scientific_name") or "").strip().lower()
        tid = sp.get("taxon_id") or sp.get("inat_taxon_id")
        if cname:
            by_name[cname] = sp
        if sname:
            by_sci[sname] = sp
        if tid:
            by_tid[int(tid)] = sp
        for ltid in sp.get("legacy_taxon_ids") or []:
            by_tid[int(ltid)] = sp

    with open(FRONTEND_CFG, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    enriched_count = 0
    for item in cfg:
        cname = (item.get("name") or "").strip().lower()
        sname = (item.get("scientific_name") or "").strip().lower()
        tid = item.get("taxonomy", {}).get("taxon_id")

        match = by_name.get(cname) or by_sci.get(sname) or (by_tid.get(int(tid)) if tid else None)
        if not match:
            continue

        enriched_count += 1
        tax = item.setdefault("taxonomy", {})
        mtax = match.get("taxonomy") or {}

        # Fill 6-rank ITIS/GBIF hierarchy (never leave nulls)
        tax["kingdom"] = tax.get("kingdom") or mtax.get("kingdom") or "Animalia"
        tax["phylum"] = tax.get("phylum") or mtax.get("phylum") or "Chordata"
        tax["class"] = mtax.get("class") or tax.get("class") or "Unknown"
        tax["order"] = mtax.get("order") or tax.get("order") or "Unknown"
        tax["family"] = mtax.get("family") or tax.get("family") or "Unknown"
        tax["genus"] = mtax.get("genus") or tax.get("genus") or (
            (match.get("scientific_name") or "").split(" ")[0]
        )
        tax["species"] = mtax.get("species") or match.get("scientific_name") or tax.get("species") or item.get("scientific_name")
        if match.get("taxon_id"):
            tax["taxon_id"] = int(match["taxon_id"])

        if match.get("scientific_name") and not item.get("scientific_name"):
            item["scientific_name"] = match["scientific_name"]

        if match.get("iucn") and not item.get("iucn"):
            item["iucn"] = match["iucn"]

        if not item.get("description") and match.get("description"):
            extract = str(match["description"]).strip()
            if len(extract) > 220:
                cut = extract[:220].rsplit(".", 1)[0]
                extract = (cut + ".") if len(cut) > 60 else extract[:217] + "..."
            item["description"] = extract

        # Store authoritative model_idx for O(1) lookup in na_spatiotemporal_grid.npz
        if "model_idx" in match:
            item["grid_idx"] = int(match["model_idx"])

    for out_path in [FRONTEND_CFG, API_CFG]:
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    print(f"Enriched {enriched_count}/{len(cfg)} species in both frontend and api species_config.json")


if __name__ == "__main__":
    main()
