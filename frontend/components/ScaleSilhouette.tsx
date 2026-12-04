'use client';

import { speciesSilhouetteUrl } from '@/lib/species';

interface ScaleSilhouetteProps {
    speciesName: string;
    scaleFt?: number;
    scaleLabel?: string;
}

/**
 * Compact 6 ft human-for-scale comparison beside the species woodcut silhouette.
 * If the animal is > 6.5 ft, the human figure scales down proportionally so the animal fits.
 * If the animal is tiny (< 0.9 ft), the silhouette clamps to a readable floor height with a `zoom` note.
 */
export default function ScaleSilhouette({
    speciesName,
    scaleFt = 2.5,
    scaleLabel,
}: ScaleSilhouetteProps) {
    const safeFt = Math.max(0.25, scaleFt || 2.5);
    const referenceMaxFt = Math.max(6.0, safeFt);
    const stageMaxPx = 56;

    const humanPx = Math.round((6.0 / referenceMaxFt) * stageMaxPx);
    const rawAnimalPx = Math.round((safeFt / referenceMaxFt) * stageMaxPx);
    const isZoomed = rawAnimalPx < 16;
    const animalPx = Math.max(16, Math.min(stageMaxPx, rawAnimalPx));

    return (
        <div
            className="w-[116px] sm:w-[132px] shrink-0 bg-[#F7F3E8] border-2 border-[#162A20] rounded-xl px-2.5 py-2 tactile-shadow-sm flex flex-col justify-between"
            title={`Scale vs. 6 ft person (${scaleLabel || `~${safeFt} ft`})`}
        >
            <div className="flex items-center justify-between text-[8px] font-mono-tech font-extrabold uppercase tracking-wider text-[#5A655E]">
                <span>SCALE</span>
                <span>{isZoomed ? 'ZOOMED' : '6 FT REF'}</span>
            </div>

            <div className="h-[62px] flex items-end justify-center gap-2 border-b-2 border-[#162A20]/30 pb-1 mt-1 px-1">
                {/* 6 ft standing human silhouette */}
                <div className="flex flex-col items-center shrink-0">
                    <svg
                        viewBox="0 0 24 64"
                        style={{ height: `${humanPx}px` }}
                        className="w-auto text-[#162A20]/45"
                        aria-hidden="true"
                    >
                        <circle cx="12" cy="7" r="4.5" fill="currentColor" />
                        <path
                            d="M7 14 C7 12.5 17 12.5 17 14 L19 31 L16 32 L15 21 L15 37 L16 62 L12.8 62 L12 41 L11.2 62 L8 62 L9 37 L9 21 L8 32 L5 31 Z"
                            fill="currentColor"
                        />
                    </svg>
                </div>

                {/* Animal woodcut silhouette */}
                <div className="flex items-end justify-center min-w-0">
                    <img
                        src={speciesSilhouetteUrl(speciesName)}
                        alt={`${speciesName} scale silhouette`}
                        style={{ height: `${animalPx}px` }}
                        className="w-auto max-w-[54px] object-contain object-bottom brightness-0 opacity-85"
                    />
                </div>
            </div>

            <div className="flex items-center justify-between text-[9px] font-mono-tech font-extrabold text-[#162A20] mt-1">
                <span className="text-[#5A655E]">6 ft</span>
                <span className="text-[#C84B31] truncate ml-1">{scaleLabel || `~${safeFt} ft`}</span>
            </div>
        </div>
    );
}
