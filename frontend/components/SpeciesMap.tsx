"use client";

import {
  MapContainer,
  TileLayer,
  Marker,
  Popup,
  LayersControl,
  useMap,
} from "react-leaflet";
import "leaflet/dist/leaflet.css";
import L from "leaflet";
import { useEffect, useState } from "react";
import { speciesThumbUrl, speciesIconUrl } from "@/lib/species";
import { createPikaLocationIcon } from "@/lib/pikaPin";

const currentLocIcon = createPikaLocationIcon(true);

const LAT_MIN = 10.0;
const LAT_MAX = 75.0;
const LNG_MIN = -172.0;
const LNG_MAX = -50.0;
const CANVAS_W = 540;
const CANVAS_H = 340;

function mercY(lat: number): number {
  const clamped = Math.max(-85, Math.min(85, lat));
  return Math.log(Math.tan(Math.PI / 4 + (clamped * Math.PI) / 360));
}

interface SeasonalCell {
  lat?: number;
  lng?: number;
  bounds: [[number, number], [number, number]];
  season: "year_round" | "summer" | "winter";
  count: number;
}

interface Props {
  taxonId: number;
  userLat?: number;
  userLng?: number;
  animalName: string;
  category?: "Native" | "Introduced" | "Domestic";
  observations?: Array<{ lat: number; lng: number; date: Date }>;
}

const SEASON_RGB: Record<SeasonalCell["season"], { fill: [number, number, number]; edge: [number, number, number] }> = {
  year_round: { fill: [35, 71, 51], edge: [22, 42, 32] }, // Ranger Spruce #234733 -> #162A20 edge
  summer: { fill: [232, 184, 75], edge: [148, 102, 18] }, // Sunlit Gold #E8B84B
  winter: { fill: [43, 91, 108], edge: [23, 55, 69] },    // Coastal Slate #2B5B6C
};

function SmoothRangeCanvasOverlay({
  cells,
  mode,
  maxCount,
}: {
  cells: SeasonalCell[];
  mode: "contour" | "heatmap";
  maxCount: number;
}) {
  const map = useMap();

  useEffect(() => {
    if (!cells.length) return;

    const myMin = mercY(LAT_MIN);
    const myMax = mercY(LAT_MAX);
    const mySpan = myMax - myMin;
    const lngSpan = LNG_MAX - LNG_MIN;

    const yrField = new Float32Array(CANVAS_W * CANVAS_H);
    const sumField = new Float32Array(CANVAS_W * CANVAS_H);
    const winField = new Float32Array(CANVAS_W * CANVAS_H);
    const totField = new Float32Array(CANVAS_W * CANVAS_H);

    // Precompute Gaussian kernel in Web-Mercator pixel space (~1.5° smooth feather)
    const kernelR = 11;
    const sigma = 4.3;
    const invTwoSigma2 = 1.0 / (2.0 * sigma * sigma);
    const kSize = kernelR * 2 + 1;
    const kernel = new Float32Array(kSize * kSize);
    for (let dy = -kernelR; dy <= kernelR; dy++) {
      for (let dx = -kernelR; dx <= kernelR; dx++) {
        kernel[(dy + kernelR) * kSize + (dx + kernelR)] = Math.exp(
          -(dx * dx + dy * dy) * invTwoSigma2
        );
      }
    }

    for (const cell of cells) {
      const lat = cell.lat ?? (cell.bounds[0][0] + cell.bounds[1][0]) * 0.5;
      const lng = cell.lng ?? (cell.bounds[0][1] + cell.bounds[1][1]) * 0.5;
      if (lat < LAT_MIN || lat > LAT_MAX || lng < LNG_MIN || lng > LNG_MAX) {
        continue;
      }

      const cx = Math.round(((lng - LNG_MIN) / lngSpan) * (CANVAS_W - 1));
      const cy = Math.round(((myMax - mercY(lat)) / mySpan) * (CANVAS_H - 1));

      // Smooth log compression for range continuity + linear/log blend for heatmap
      const weight =
        mode === "heatmap"
          ? Math.log1p(cell.count)
          : Math.min(2.6, 0.75 + 0.5 * Math.log1p(cell.count));

      const targetSeason =
        cell.season === "summer"
          ? sumField
          : cell.season === "winter"
          ? winField
          : yrField;

      const y0 = Math.max(0, cy - kernelR);
      const y1 = Math.min(CANVAS_H - 1, cy + kernelR);
      const x0 = Math.max(0, cx - kernelR);
      const x1 = Math.min(CANVAS_W - 1, cx + kernelR);

      for (let py = y0; py <= y1; py++) {
        const kRow = (py - cy + kernelR) * kSize;
        const rowOff = py * CANVAS_W;
        for (let px = x0; px <= x1; px++) {
          const kv = kernel[kRow + (px - cx + kernelR)];
          if (kv < 0.02) continue;
          const idx = rowOff + px;
          const add = kv * weight;
          totField[idx] += add;
          targetSeason[idx] += add;
        }
      }
    }

    let maxVal = 0;
    for (let i = 0; i < totField.length; i++) {
      if (totField[i] > maxVal) maxVal = totField[i];
    }
    if (maxVal <= 0) return;

    const canvas = document.createElement("canvas");
    canvas.width = CANVAS_W;
    canvas.height = CANVAS_H;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = ctx.createImageData(CANVAS_W, CANVAS_H);
    const data = img.data;

    if (mode === "contour") {
      // Smooth threshold isolates real contiguous habitats with organic smoothed contour borders
      const thresh = Math.max(0.28, maxVal * 0.06);
      const mask = new Uint8Array(CANVAS_W * CANVAS_H);
      for (let i = 0; i < totField.length; i++) {
        if (totField[i] >= thresh) mask[i] = 1;
      }

      for (let py = 0; py < CANVAS_H; py++) {
        const rowOff = py * CANVAS_W;
        for (let px = 0; px < CANVAS_W; px++) {
          const i = rowOff + px;
          if (!mask[i]) continue;

          // Pick dominant season at pixel
          const yr = yrField[i];
          const su = sumField[i];
          const wi = winField[i];
          const dom: SeasonalCell["season"] =
            su > yr * 1.05 && su >= wi
              ? "summer"
              : wi > yr * 1.05 && wi > su
              ? "winter"
              : "year_round";
          const palette = SEASON_RGB[dom];

          const isEdge =
            px === 0 ||
            px === CANVAS_W - 1 ||
            py === 0 ||
            py === CANVAS_H - 1 ||
            !mask[i - 1] ||
            !mask[i + 1] ||
            !mask[i - CANVAS_W] ||
            !mask[i + CANVAS_W];

          const p = i * 4;
          if (isEdge) {
            data[p] = palette.edge[0];
            data[p + 1] = palette.edge[1];
            data[p + 2] = palette.edge[2];
            data[p + 3] = 220;
          } else {
            data[p] = palette.fill[0];
            data[p + 1] = palette.fill[1];
            data[p + 2] = palette.fill[2];
            data[p + 3] = 108;
          }
        }
      }
    } else {
      // Continuous non-pixelated Field Press heatmap ramp:
      // Transparent -> Sunlit Gold (#E8B84B) -> Terracotta (#C84B31) -> Deep Ember (#7C1D13)
      const normDenom = Math.max(1e-5, Math.log1p(Math.max(maxVal, Math.log1p(maxCount) * 0.6)));
      for (let i = 0; i < totField.length; i++) {
        const v = totField[i];
        if (v < 0.04) continue;
        const t = Math.min(1, Math.log1p(v) / normDenom);
        if (t < 0.06) continue;

        let r: number;
        let g: number;
        let b: number;
        if (t < 0.5) {
          const u = t / 0.5;
          r = Math.round(244 + (232 - 244) * u);
          g = Math.round(222 + (184 - 222) * u);
          b = Math.round(155 + (75 - 155) * u);
        } else if (t < 0.8) {
          const u = (t - 0.5) / 0.3;
          r = Math.round(232 + (200 - 232) * u);
          g = Math.round(184 + (75 - 184) * u);
          b = Math.round(75 + (49 - 75) * u);
        } else {
          const u = (t - 0.8) / 0.2;
          r = Math.round(200 + (124 - 200) * u);
          g = Math.round(75 + (29 - 75) * u);
          b = Math.round(49 + (19 - 49) * u);
        }

        const p = i * 4;
        data[p] = r;
        data[p + 1] = g;
        data[p + 2] = b;
        data[p + 3] = Math.round(Math.min(220, Math.pow(t, 0.85) * 215));
      }
    }

    ctx.putImageData(img, 0, 0);
    const dataUrl = canvas.toDataURL("image/png");
    const overlay = L.imageOverlay(
      dataUrl,
      [
        [LAT_MIN, LNG_MIN],
        [LAT_MAX, LNG_MAX],
      ],
      { opacity: 0.92, interactive: false }
    );
    overlay.addTo(map);

    return () => {
      map.removeLayer(overlay);
    };
  }, [cells, mode, maxCount, map]);

  return null;
}

export default function SpeciesMap({
  taxonId,
  userLat,
  userLng,
  animalName,
  category = "Native",
  observations = [],
}: Props) {
  const centerLat = observations[0]?.lat ?? userLat ?? 39.8;
  const centerLng = observations[0]?.lng ?? userLng ?? -98.5;
  const [hasIUCNRange, setHasIUCNRange] = useState(false);
  const [seasonalCells, setSeasonalCells] = useState<SeasonalCell[]>([]);
  const [rangeMode, setRangeMode] = useState<string>("empirical");
  const [maxCount, setMaxCount] = useState<number>(1);
  const [viewMode, setViewMode] = useState<"contour" | "heatmap">("contour");

  useEffect(() => {
    if (taxonId <= 0) return;

    setHasIUCNRange(false);
    setSeasonalCells([]);
    setRangeMode("empirical");

    const checkIUCN = async () => {
      try {
        const response = await fetch(
          `https://api.inaturalist.org/v1/taxon_ranges/${taxonId}/5/8/11.png`,
          { method: "HEAD" }
        );
        const contentLength = response.headers.get("content-length");
        setHasIUCNRange(
          response.ok && contentLength !== null && parseInt(contentLength) > 1000
        );
      } catch {
        setHasIUCNRange(false);
      }
    };

    const fetchSeasonalRange = async () => {
      try {
        const API_BASE =
          process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
        const res = await fetch(
          `${API_BASE}/species/seasonal-range?taxon_id=${taxonId}`
        );
        if (res.ok) {
          const data = await res.json();
          setSeasonalCells(data.cells || []);
          setRangeMode(data.range_mode || "empirical");
          setMaxCount(data.max_count || 1);
        }
      } catch {
        setSeasonalCells([]);
      }
    };

    checkIUCN();
    fetchSeasonalRange();
  }, [taxonId]);

  const getAnimalIcon = () => {
    return L.icon({
      iconUrl: speciesThumbUrl(animalName) || speciesIconUrl(animalName),
      iconSize: [46, 46],
      iconAnchor: [23, 23],
      className: "cutout-animal-art",
    });
  };

  return (
    <div className="h-full w-full overflow-hidden relative z-0">
      {/* Top-Left Smooth Range / Heatmap Mode Switcher */}
      {rangeMode !== "widespread_domestic" && (
        <div className="absolute top-3 left-14 z-[1000] flex items-center gap-1 bg-[#FBF8F1]/95 p-1 rounded-full border-2 border-[#162A20] tactile-shadow-sm">
          <button
            onClick={() => setViewMode("contour")}
            className={`px-3 py-1 rounded-full font-mono-tech text-[10px] font-extrabold uppercase tracking-wider transition-colors cursor-pointer ${
              viewMode === "contour"
                ? "bg-[#162A20] text-[#F4DE9B]"
                : "text-[#162A20] hover:bg-[#F4DE9B]/60"
            }`}
          >
            Smooth Range
          </button>
          <button
            onClick={() => setViewMode("heatmap")}
            className={`px-3 py-1 rounded-full font-mono-tech text-[10px] font-extrabold uppercase tracking-wider transition-colors cursor-pointer ${
              viewMode === "heatmap"
                ? "bg-[#C84B31] text-[#FBF8F1]"
                : "text-[#162A20] hover:bg-[#F4DE9B]/60"
            }`}
          >
            Density Heat
          </button>
        </div>
      )}

      {/* Domestic Companion Banner */}
      {(rangeMode === "widespread_domestic" || category === "Domestic") && (
        <div className="absolute top-3 left-14 z-[1000] bg-[#FBF8F1]/95 px-3.5 py-1.5 rounded-full border-2 border-[#162A20] tactile-shadow-sm font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#162A20]">
          Widespread Domestic Companion · Present Continent-Wide
        </div>
      )}

      <MapContainer
        center={[centerLat, centerLng]}
        zoom={4}
        style={{ height: "100%", width: "100%" }}
        scrollWheelZoom={true}
      >
        <LayersControl position="topright">
          <LayersControl.BaseLayer checked name="Topographic Atlas">
            <TileLayer
              url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}"
              attribution="Tiles &copy; Esri, USGS, NPS"
            />
          </LayersControl.BaseLayer>

          <LayersControl.BaseLayer name="OpenStreetMap">
            <TileLayer
              url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
              attribution="&copy; OpenStreetMap contributors"
            />
          </LayersControl.BaseLayer>

          <LayersControl.BaseLayer name="Satellite">
            <TileLayer
              url="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
              attribution="Tiles &copy; Esri"
            />
          </LayersControl.BaseLayer>

          {taxonId > 0 && category !== "Domestic" && (
            <>
              <LayersControl.Overlay
                checked={category === "Introduced"}
                name="Introduced Records (iNat)"
              >
                <TileLayer
                  opacity={0.55}
                  url={`https://api.inaturalist.org/v1/grid/{z}/{x}/{y}.png?taxon_id=${taxonId}&color=%23C84B31&captive=false&quality_grade=research&native=false&verifiable=true`}
                />
              </LayersControl.Overlay>

              <LayersControl.Overlay name="Exact Sightings (iNat)">
                <TileLayer
                  opacity={0.95}
                  url={`https://api.inaturalist.org/v1/points/{z}/{x}/{y}.png?taxon_id=${taxonId}&color=%23162A20&captive=false&quality_grade=research&verifiable=true`}
                />
              </LayersControl.Overlay>

              {hasIUCNRange && (
                <LayersControl.Overlay name="IUCN Range Polygon">
                  <TileLayer
                    opacity={0.45}
                    url={`https://api.inaturalist.org/v1/taxon_ranges/${taxonId}/{z}/{x}/{y}.png`}
                  />
                </LayersControl.Overlay>
              )}
            </>
          )}
        </LayersControl>

        {seasonalCells.length > 0 && rangeMode !== "widespread_domestic" && (
          <SmoothRangeCanvasOverlay
            cells={seasonalCells}
            mode={viewMode}
            maxCount={maxCount}
          />
        )}

        {userLat !== undefined && userLng !== undefined && (
          <Marker position={[userLat, userLng]} icon={currentLocIcon}>
            <Popup>Your Current Location</Popup>
          </Marker>
        )}

        {observations.map((obs, i) => (
          <Marker key={i} position={[obs.lat, obs.lng]} icon={getAnimalIcon()}>
            <Popup>
              <div className="text-center p-1">
                <strong className="text-[#162A20] font-extrabold">{animalName}</strong>
                <br />
                <span className="font-mono-tech text-[11px] text-[#5A655E]">
                  Spotted: {obs.date.toLocaleDateString()}
                </span>
              </div>
            </Popup>
          </Marker>
        ))}
      </MapContainer>

      {/* Archival Range Legend */}
      <div className="absolute bottom-3 left-3 bg-[#FBF8F1]/95 p-2.5 rounded-xl text-xs text-[#162A20] z-[1000] border-2 border-[#162A20] tactile-shadow-sm font-mono-tech">
        {rangeMode === "widespread_domestic" || category === "Domestic" ? (
          <div className="flex items-center gap-2">
            <div className="w-3.5 h-3.5 rounded-full bg-[#F4DE9B] border border-[#162A20]" />
            <span className="font-bold text-[10px]">Continent-Wide Domestic</span>
          </div>
        ) : viewMode === "heatmap" ? (
          <div className="space-y-1">
            <span className="font-extrabold text-[10px] uppercase tracking-wider block">
              Sighting Density
            </span>
            <div className="flex items-center gap-1.5">
              <span className="text-[9px] text-[#5A655E]">Low</span>
              <div className="w-24 h-2.5 rounded-full border border-[#162A20] bg-gradient-to-r from-[#F4DE9B] via-[#E8B84B] to-[#C84B31]" />
              <span className="text-[9px] font-bold text-[#C84B31]">High</span>
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-1">
            <div className="flex items-center gap-2">
              <div className="w-3.5 h-2.5 rounded-xs bg-[#234733]/60 border border-[#162A20]" />
              <span className="font-bold text-[10px]">Year-Round</span>
            </div>
            <div className="flex items-center gap-2">
              <div className="w-3.5 h-2.5 rounded-xs bg-[#E8B84B]/70 border border-[#946612]" />
              <span className="font-bold text-[10px]">Summer (Apr–Sep)</span>
            </div>
            <div className="flex items-center gap-2">
              <div className="w-3.5 h-2.5 rounded-xs bg-[#2B5B6C]/60 border border-[#173745]" />
              <span className="font-bold text-[10px]">Winter (Oct–Mar)</span>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
