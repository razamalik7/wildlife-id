"""Offline Spatio-Temporal Park Spotability, Field Checklists & Seasonal Range Engine.

Powered by cv/data/na_spatiotemporal_grid.npz (1.93M North American empirical records),
frontend/public/parks.json (2,420+ National Parks, USFWS Refuges, State & County Parks),
and api/species_config.json (authoritative ITIS/GBIF taxonomy + grid_idx).
"""

from __future__ import annotations

import base64
import gzip
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COMPACT_GRID_PATH = Path(__file__).resolve().parent / "geo_grid_100.b64.txt"
GRID_PATH = ROOT / "cv" / "data" / "na_spatiotemporal_grid.npz"
PARKS_PATH = ROOT / "frontend" / "public" / "parks.json"
SPECIES_CFG_PATH = ROOT / "api" / "species_config.json"

LAT_MIN = 10.0
LAT_MAX = 75.0
LNG_MIN = -172.0
LNG_MAX = -50.0
STEP_DEG = 1.0
N_LAT = 65
N_LNG = 122
N_CELLS = N_LAT * N_LNG
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def lat_lng_to_cell(lat: float, lng: float) -> tuple[int, int, int] | None:
    if not (LAT_MIN <= lat <= LAT_MAX and LNG_MIN <= lng <= LNG_MAX):
        return None
    la = int(max(0, min(N_LAT - 1, math.floor((lat - LAT_MIN) / STEP_DEG))))
    lo = int(max(0, min(N_LNG - 1, math.floor((lng - LNG_MIN) / STEP_DEG))))
    return la, lo, la * N_LNG + lo


def cell_to_bounds(cell_id: int) -> list[list[float]]:
    la = cell_id // N_LNG
    lo = cell_id % N_LNG
    s = LAT_MIN + la * STEP_DEG
    w = LNG_MIN + lo * STEP_DEG
    return [[s, w], [s + STEP_DEG, w + STEP_DEG]]


def _neighbor_cells(la: int, lo: int) -> list[tuple[int, float]]:
    out = []
    for dlat in (-1, 0, 1):
        for dlng in (-1, 0, 1):
            nla, nlo = la + dlat, lo + dlng
            if 0 <= nla < N_LAT and 0 <= nlo < N_LNG:
                w = 1.0 if (dlat == 0 and dlng == 0) else 0.35
                out.append((nla * N_LNG + nlo, w))
    return out


def _spotability_tier(score: float, max_score: float) -> str:
    if max_score <= 0 or score <= 0:
        return "Rare"
    ratio = score / max_score
    if ratio >= 0.45 or score >= 40:
        return "Abundant"
    if ratio >= 0.18 or score >= 12:
        return "Common"
    if ratio >= 0.05 or score >= 3:
        return "Uncommon"
    return "Rare"


def _format_peak_months(month_counts: np.ndarray) -> str:
    total = float(month_counts.sum())
    if total <= 0:
        return "Year-Round"
    active = [i for i in range(12) if month_counts[i] >= total * 0.06]
    if len(active) >= 9:
        return "Year-Round"
    if not active:
        top = int(np.argmax(month_counts))
        return MONTH_NAMES[top]
    return f"{MONTH_NAMES[active[0]]}–{MONTH_NAMES[active[-1]]}"


class GeoAtlasEngine:
    def __init__(self) -> None:
        self.ready = False
        self.parks: list[dict[str, Any]] = []
        self.species_cfg: list[dict[str, Any]] = []
        self.taxon_to_grid_idx: dict[int, int] = {}
        self.grid_idx_to_species: dict[int, dict[str, Any]] = {}
        # species_grid[grid_idx] -> dict[cell_id, np.ndarray(12, float32)]
        self.species_cells: dict[int, dict[int, np.ndarray]] = {}
        # cell_species[cell_id] -> dict[grid_idx, np.ndarray(12, float32)]
        self.cell_species: dict[int, dict[int, np.ndarray]] = {}
        self._load()

    def _load(self) -> None:
        try:
            if PARKS_PATH.exists():
                with open(PARKS_PATH, "r", encoding="utf-8") as f:
                    self.parks = json.load(f)
            if SPECIES_CFG_PATH.exists():
                with open(SPECIES_CFG_PATH, "r", encoding="utf-8") as f:
                    self.species_cfg = json.load(f)

            tracked_gidxs: set[int] = set()
            for sp in self.species_cfg:
                gidx = sp.get("grid_idx")
                tid = sp.get("taxonomy", {}).get("taxon_id")
                if gidx is not None:
                    gidx = int(gidx)
                    tracked_gidxs.add(gidx)
                    self.grid_idx_to_species[gidx] = sp
                    if tid:
                        self.taxon_to_grid_idx[int(tid)] = gidx

            if not tracked_gidxs:
                return

            if COMPACT_GRID_PATH.exists():
                raw_gz = base64.b64decode(COMPACT_GRID_PATH.read_text(encoding="ascii"))
                gd = json.loads(gzip.decompress(raw_gz).decode("utf-8"))
                c_list, m_list, s_list, v_list = gd["c"], gd["m"], gd["s"], gd["v"]
            elif GRID_PATH.exists():
                npz = np.load(GRID_PATH)
                mask = np.isin(npz["species_idxs"], list(tracked_gidxs))
                c_list = npz["cell_ids"][mask].tolist()
                m_list = npz["months"][mask].tolist()
                s_list = npz["species_idxs"][mask].tolist()
                v_list = npz["counts"][mask].tolist()
            else:
                return

            for cid, mo, gidx, val in zip(c_list, m_list, s_list, v_list):
                if not (0 <= mo < 12):
                    continue
                sp_map = self.species_cells.setdefault(gidx, {})
                arr = sp_map.get(cid)
                if arr is None:
                    arr = np.zeros(12, dtype=np.float32)
                    sp_map[cid] = arr
                arr[mo] += val

                c_map = self.cell_species.setdefault(cid, {})
                c_arr_m = c_map.get(gidx)
                if c_arr_m is None:
                    c_arr_m = np.zeros(12, dtype=np.float32)
                    c_map[gidx] = c_arr_m
                c_arr_m[mo] += val

            self.ready = True
            print(
                f"GeoAtlasEngine ready: {len(self.parks)} parks, "
                f"{len(self.species_cells)} species indexed from na_spatiotemporal_grid.npz"
            )
        except Exception as e:
            print(f"GeoAtlasEngine init warning: {e}")

    def get_parks_for_species(self, taxon_id: int, month: int | None = None) -> dict[str, Any]:
        gidx = self.taxon_to_grid_idx.get(int(taxon_id))
        if gidx is None or gidx not in self.species_cells:
            return {"results": [], "total_observations_scanned": 0, "parks_found": 0, "source": "offline_grid"}

        sp_cells = self.species_cells[gidx]
        total_obs = int(sum(float(v.sum()) for v in sp_cells.values()))

        # month: 1..12 for specific month, 0 or None for year-round (or current month if requested)
        m_idx = (month - 1) if (month is not None and 1 <= month <= 12) else None

        scored: list[tuple[float, dict[str, Any], np.ndarray]] = []
        for park in self.parks:
            cell_info = lat_lng_to_cell(park["lat"], park["lng"])
            if cell_info is None:
                continue
            la, lo, _ = cell_info
            agg_months = np.zeros(12, dtype=np.float32)
            for ncid, weight in _neighbor_cells(la, lo):
                vec = sp_cells.get(ncid)
                if vec is not None:
                    agg_months += vec * weight

            score = float(agg_months[m_idx]) if m_idx is not None else float(agg_months.sum())
            if score >= 0.5:
                scored.append((score, park, agg_months))

        if not scored:
            return {"results": [], "total_observations_scanned": total_obs, "parks_found": 0, "source": "offline_grid"}

        scored.sort(key=lambda x: x[0], reverse=True)
        max_score = scored[0][0]

        results = []
        for score, park, agg_months in scored[:250]:
            results.append(
                {
                    "id": park["id"],
                    "name": park["name"],
                    "lat": park["lat"],
                    "lng": park["lng"],
                    "state": park.get("state", "US"),
                    "country": park.get("country", "US"),
                    "type": park.get("type", "Protected Area"),
                    "observationCount": max(1, int(round(score))),
                    "spotability": _spotability_tier(score, max_score),
                    "peakMonths": _format_peak_months(agg_months),
                }
            )

        return {
            "results": results,
            "total_observations_scanned": total_obs,
            "parks_found": len(results),
            "month": month or 0,
            "source": "offline_grid",
        }

    def get_checklist_for_location(
        self, lat: float, lng: float, month: int | None = None
    ) -> dict[str, Any]:
        cell_info = lat_lng_to_cell(lat, lng)
        if cell_info is None or not self.ready:
            return {"species": [], "count": 0, "month": month or datetime.now().month}

        la, lo, _ = cell_info
        m_idx = (month - 1) if (month is not None and 1 <= month <= 12) else None

        sp_scores: dict[int, np.ndarray] = {}
        for ncid, weight in _neighbor_cells(la, lo):
            cmap = self.cell_species.get(ncid)
            if not cmap:
                continue
            for gidx, vec in cmap.items():
                acc = sp_scores.get(gidx)
                if acc is None:
                    acc = np.zeros(12, dtype=np.float32)
                    sp_scores[gidx] = acc
                acc += vec * weight

        ranked: list[tuple[float, int, np.ndarray]] = []
        for gidx, vec in sp_scores.items():
            sc = float(vec[m_idx]) if m_idx is not None else float(vec.sum())
            if sc >= 0.4:
                ranked.append((sc, gidx, vec))

        ranked.sort(key=lambda x: x[0], reverse=True)
        max_sc = ranked[0][0] if ranked else 1.0

        checklist = []
        for sc, gidx, vec in ranked:
            sp = self.grid_idx_to_species.get(gidx)
            if not sp:
                continue
            checklist.append(
                {
                    "name": sp["name"],
                    "scientific_name": sp.get("scientific_name", ""),
                    "category": sp.get("category", "Native"),
                    "class": sp.get("taxonomy", {}).get("class", "Unknown"),
                    "count": max(1, int(round(sc))),
                    "spotability": _spotability_tier(sc, max_sc),
                    "peakMonths": _format_peak_months(vec),
                }
            )

        return {
            "species": checklist,
            "count": len(checklist),
            "month": month or 0,
        }

    def get_seasonal_range(self, taxon_id: int) -> dict[str, Any]:
        gidx = self.taxon_to_grid_idx.get(int(taxon_id))
        if gidx is None or gidx not in self.species_cells:
            return {"cells": [], "total_cells": 0}

        sp_cells = self.species_cells[gidx]
        # Classify each 1x1 cell into year_round, summer (Apr-Sep), or winter (Oct-Mar)
        summer_idxs = [3, 4, 5, 6, 7, 8]
        winter_idxs = [0, 1, 2, 9, 10, 11]

        cells = []
        for cid, vec in sp_cells.items():
            total = float(vec.sum())
            if total < 1.0:
                continue
            summer = float(vec[summer_idxs].sum())
            winter = float(vec[winter_idxs].sum())
            if summer >= total * 0.72:
                season = "summer"
            elif winter >= total * 0.72:
                season = "winter"
            else:
                season = "year_round"

            cells.append(
                {
                    "bounds": cell_to_bounds(cid),
                    "season": season,
                    "count": int(round(total)),
                }
            )

        return {"cells": cells, "total_cells": len(cells)}


GEO_ATLAS = GeoAtlasEngine()
