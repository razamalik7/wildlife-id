'use client';

import { useState } from 'react';
import { speciesSilhouetteUrl } from '@/lib/species';

export type ScaleRefId =
    | 'apple'
    | 'soda_can'
    | 'banana'
    | 'cereal_box'
    | 'park_bench'
    | 'person'
    | 'sedan';

interface RefObjectSpec {
    id: ScaleRefId;
    name: string;
    dimText: string;
    widthFt: number;
    heightFt: number;
}

const REF_OBJECTS: Record<ScaleRefId, RefObjectSpec> = {
    apple: {
        id: 'apple',
        name: 'Apple',
        dimText: '3.5 in tall',
        widthFt: 0.29,
        heightFt: 0.29,
    },
    soda_can: {
        id: 'soda_can',
        name: 'Soda Can',
        dimText: '4.8 in tall',
        widthFt: 0.22,
        heightFt: 0.4,
    },
    banana: {
        id: 'banana',
        name: 'Banana',
        dimText: '7.5 in long',
        widthFt: 0.625,
        heightFt: 0.25,
    },
    cereal_box: {
        id: 'cereal_box',
        name: 'Cereal Box',
        dimText: '12 in tall',
        widthFt: 0.67,
        heightFt: 1.0,
    },
    park_bench: {
        id: 'park_bench',
        name: 'Park Bench',
        dimText: '6 ft wide · 2.8 ft tall',
        widthFt: 6.0,
        heightFt: 2.8,
    },
    person: {
        id: 'person',
        name: '6 ft Person',
        dimText: '6.0 ft tall',
        widthFt: 1.8,
        heightFt: 6.0,
    },
    sedan: {
        id: 'sedan',
        name: 'Sedan',
        dimText: '15 ft long · 4.8 ft tall',
        widthFt: 15.0,
        heightFt: 4.8,
    },
};

function ReferenceSvg({
    refId,
    widthPx,
    heightPx,
}: {
    refId: ScaleRefId;
    widthPx: number;
    heightPx: number;
}) {
    const style = {
        width: `${Math.max(6, Math.round(widthPx))}px`,
        height: `${Math.max(8, Math.round(heightPx))}px`,
    };

    if (refId === 'apple') {
        return (
            <svg viewBox="0 0 40 42" style={style} className="text-[#C84B31]" aria-hidden="true">
                <path d="M20 9 C21 5 24 3 27 3 C26 7 23 9 20 9 Z" fill="#234733" />
                <path d="M19 4 L21 4 L21 11 L19 11 Z" fill="#162A20" />
                <path
                    d="M20 11 C15 9 8 12 8 21 C8 30 13 38 17 38 C18.5 38 19.3 37 20 37 C20.7 37 21.5 38 23 38 C27 38 32 30 32 21 C32 12 25 9 20 11 Z"
                    fill="currentColor"
                    stroke="#162A20"
                    strokeWidth="2"
                />
            </svg>
        );
    }

    if (refId === 'soda_can') {
        return (
            <svg viewBox="0 0 28 50" style={style} className="text-[#C84B31]" aria-hidden="true">
                <rect x="4" y="6" width="20" height="40" rx="3" fill="#EAE3D2" stroke="#162A20" strokeWidth="2.2" />
                <path d="M6 6 L9 3 L19 3 L22 6 Z" fill="#162A20" />
                <rect x="5" y="16" width="18" height="16" fill="currentColor" />
                <circle cx="14" cy="24" r="4" fill="#F4DE9B" />
            </svg>
        );
    }

    if (refId === 'banana') {
        return (
            <svg viewBox="0 0 90 36" style={style} className="text-[#E8B84B]" aria-hidden="true">
                <path
                    d="M6 12 C18 28 56 32 82 14 C84 12 86 14 85 17 C62 38 18 35 4 17 C2 15 4 11 6 12 Z"
                    fill="currentColor"
                    stroke="#162A20"
                    strokeWidth="2.4"
                />
                <path d="M81 13 L86 9 L87 12 L83 15 Z" fill="#162A20" />
            </svg>
        );
    }

    if (refId === 'cereal_box') {
        return (
            <svg viewBox="0 0 48 72" style={style} aria-hidden="true">
                <rect x="4" y="3" width="40" height="66" rx="2" fill="#F4DE9B" stroke="#162A20" strokeWidth="2.4" />
                <rect x="8" y="9" width="32" height="14" rx="2" fill="#C84B31" />
                <circle cx="24" cy="43" r="11" fill="#FBF8F1" stroke="#162A20" strokeWidth="2" />
                <path d="M16 43 C16 50 32 50 32 43 Z" fill="#234733" />
            </svg>
        );
    }

    if (refId === 'park_bench') {
        return (
            <svg viewBox="0 0 120 56" style={style} aria-hidden="true">
                {/* Backrest slats */}
                <rect x="10" y="6" width="100" height="6" rx="1.5" fill="#7A4B08" stroke="#162A20" strokeWidth="1.8" />
                <rect x="10" y="15" width="100" height="6" rx="1.5" fill="#7A4B08" stroke="#162A20" strokeWidth="1.8" />
                <rect x="10" y="24" width="100" height="6" rx="1.5" fill="#7A4B08" stroke="#162A20" strokeWidth="1.8" />
                {/* Seat */}
                <rect x="6" y="34" width="108" height="7" rx="2" fill="#9E6214" stroke="#162A20" strokeWidth="2" />
                {/* Iron legs */}
                <rect x="14" y="4" width="5" height="50" fill="#162A20" />
                <rect x="101" y="4" width="5" height="50" fill="#162A20" />
            </svg>
        );
    }

    if (refId === 'sedan') {
        return (
            <svg viewBox="0 0 180 58" style={style} aria-hidden="true">
                <path
                    d="M12 36 L16 24 L48 21 L72 8 L128 8 L152 22 L170 26 L172 39 L12 39 Z"
                    fill="#234733"
                    stroke="#162A20"
                    strokeWidth="2.5"
                />
                <path d="M54 21 L74 11 L101 11 L101 21 Z" fill="#FBF8F1" stroke="#162A20" strokeWidth="1.8" />
                <path d="M106 11 L126 11 L144 21 L106 21 Z" fill="#FBF8F1" stroke="#162A20" strokeWidth="1.8" />
                <circle cx="44" cy="42" r="12" fill="#162A20" />
                <circle cx="44" cy="42" r="5.5" fill="#EAE3D2" />
                <circle cx="138" cy="42" r="12" fill="#162A20" />
                <circle cx="138" cy="42" r="5.5" fill="#EAE3D2" />
            </svg>
        );
    }

    // Default: 'person' (6 ft hiker)
    return (
        <svg viewBox="0 0 30 96" style={style} className="text-[#162A20]/75" aria-hidden="true">
            <circle cx="15" cy="9" r="6.5" fill="currentColor" />
            <path
                d="M7 20 C7 17 23 17 23 20 L26 47 L21 48 L19.5 31 L19.5 55 L21 94 L16 94 L15 62 L14 94 L9 94 L10.5 55 L10.5 31 L9 48 L4 47 Z"
                fill="currentColor"
            />
        </svg>
    );
}

interface ScaleSilhouetteProps {
    speciesName: string;
    scaleFt?: number;
    scaleLabel?: string;
    scaleAxis?: 'height' | 'length';
    scaleRef?: string;
    silBbox?: [number, number, number];
}

export default function ScaleSilhouette({
    speciesName,
    scaleFt = 2.5,
    scaleLabel,
    scaleAxis = 'height',
    scaleRef = 'person',
    silBbox = [0.7, 0.7, 0.15],
}: ScaleSilhouetteProps) {
    const defaultRefId: ScaleRefId =
        scaleRef in REF_OBJECTS ? (scaleRef as ScaleRefId) : 'person';
    const [usePersonOverride, setUsePersonOverride] = useState(false);

    const activeRefId: ScaleRefId = usePersonOverride ? 'person' : defaultRefId;
    const refSpec = REF_OBJECTS[activeRefId];

    const [wFrac, hFrac, bottomPadFrac] = silBbox;
    const safeHFrac = Math.max(0.12, hFrac || 0.7);
    const safeWFrac = Math.max(0.12, wFrac || 0.7);
    const aspect = safeWFrac / safeHFrac;
    const safeScaleFt = Math.max(0.25, scaleFt || 2.5);

    const animalH_ft =
        scaleAxis === 'height' ? safeScaleFt : safeScaleFt / aspect;
    const animalW_ft =
        scaleAxis === 'length' ? safeScaleFt : safeScaleFt * aspect;

    // Fit both the reference object and animal silhouette at the exact same pixels-per-foot
    const MAX_STAGE_H = 148;
    const MAX_SIDE_W = 220;
    const pxPerFt = Math.min(
        MAX_STAGE_H / Math.max(refSpec.heightFt, animalH_ft),
        MAX_SIDE_W / Math.max(refSpec.widthFt, animalW_ft)
    );

    const refW_px = refSpec.widthFt * pxPerFt;
    const refH_px = refSpec.heightFt * pxPerFt;

    const opaqueH_px = Math.max(8, animalH_ft * pxPerFt);
    const imgSquarePx = opaqueH_px / safeHFrac;
    const bottomShiftPx = imgSquarePx * (bottomPadFrac ?? 0.15);

    return (
        <div className="bg-[#F7F3E8] rounded-2xl border-2 border-[#162A20] p-4 tactile-shadow-sm">
            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div>
                    <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] block">
                        TRUE-TO-LIFE SIZE COMPARISON
                    </span>
                    <p className="font-mono-tech text-xs font-extrabold text-[#162A20] mt-0.5">
                        {speciesName} ({scaleLabel || `~${safeScaleFt} ft`}) vs. {refSpec.name} (
                        {refSpec.dimText})
                    </p>
                </div>

                {defaultRefId !== 'person' && (
                    <button
                        type="button"
                        onClick={() => setUsePersonOverride((v) => !v)}
                        className="px-3 py-1 rounded-full border-2 border-[#162A20] bg-[#FBF8F1] hover:bg-[#F4DE9B] text-[#162A20] font-mono-tech text-[10px] font-extrabold uppercase tracking-wider cursor-pointer transition-colors"
                    >
                        {usePersonOverride
                            ? `Back to ${REF_OBJECTS[defaultRefId].name}`
                            : 'Compare vs. 6 ft Person'}
                    </button>
                )}
            </div>

            {/* Wide Grounded Stage */}
            <div className="relative bg-[#FBF8F1] rounded-xl border-2 border-[#162A20]/20 px-4 pt-5 pb-3 overflow-hidden">
                <div className="flex items-end justify-center gap-6 sm:gap-12 min-h-[160px] border-b-2 border-[#162A20]">
                    {/* Reference Object */}
                    <div className="flex flex-col items-center shrink-0">
                        <ReferenceSvg
                            refId={activeRefId}
                            widthPx={refW_px}
                            heightPx={refH_px}
                        />
                    </div>

                    {/* Pixel-BBox Compensated Species Silhouette (Ground-Flush) */}
                    <div
                        className="flex items-end justify-center overflow-hidden shrink-0"
                        style={{
                            height: `${Math.ceil(opaqueH_px + 2)}px`,
                            width: `${Math.max(40, Math.ceil(imgSquarePx))}px`,
                        }}
                    >
                        <img
                            src={speciesSilhouetteUrl(speciesName)}
                            alt={`${speciesName} silhouette at true scale`}
                            style={{
                                width: `${imgSquarePx}px`,
                                height: `${imgSquarePx}px`,
                                maxWidth: 'none',
                                marginBottom: `${-bottomShiftPx}px`,
                            }}
                            className="brightness-0 opacity-90 shrink-0"
                        />
                    </div>
                </div>

                <div className="flex items-center justify-center gap-8 sm:gap-16 mt-2 font-mono-tech text-[11px] font-extrabold text-[#162A20]">
                    <span className="text-[#5A655E]">
                        {refSpec.name} · {refSpec.dimText}
                    </span>
                    <span className="text-[#C84B31]">
                        {speciesName} · {scaleLabel || `~${safeScaleFt} ft`}
                    </span>
                </div>
            </div>
        </div>
    );
}
