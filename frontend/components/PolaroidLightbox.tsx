'use client';

import { useState, useEffect } from 'react';
import dynamic from 'next/dynamic';
import {
    X,
    RotateCw,
    MapPin,
    Calendar,
    Clock,
    Award,
    Sparkles,
    CheckCircle,
    ChevronLeft,
    ChevronRight,
    Download,
} from 'lucide-react';
import { SpeciesInfo, AnimalEntry } from '@/lib/AppContext';
import { downloadPolaroidSouvenir } from '@/lib/exportPolaroid';
import { BiomeIconBadge } from '@/components/FieldIcons';
import {
    getSpeciesEcosystems,
    getEncounterTierBadgeClass,
    formatLocationStamp,
    ParkRecord,
} from '@/lib/ecosystems';
import { speciesIconUrl } from '@/lib/species';

const PolaroidMiniMap = dynamic(() => import('@/components/PolaroidMiniMap'), {
    ssr: false,
});

interface PolaroidLightboxProps {
    speciesInfo: SpeciesInfo;
    entries: AnimalEntry[];
    initialIndex: number;
    parks: ParkRecord[];
    onClose: () => void;
}

function getSeasonName(date: Date): string {
    const m = date.getMonth(); // 0..11
    if (m >= 2 && m <= 4) return 'Spring';
    if (m >= 5 && m <= 7) return 'Summer';
    if (m >= 8 && m <= 10) return 'Autumn';
    return 'Winter';
}

function getTimeOfDay(date: Date): string {
    const h = date.getHours();
    if (h >= 5 && h < 8) return 'Dawn';
    if (h >= 8 && h < 12) return 'Morning';
    if (h >= 12 && h < 17) return 'Afternoon';
    if (h >= 17 && h < 20) return 'Dusk';
    return 'Night';
}

export default function PolaroidLightbox({
    speciesInfo,
    entries,
    initialIndex,
    parks,
    onClose,
}: PolaroidLightboxProps) {
    const [index, setIndex] = useState(initialIndex);
    const [isFlipped, setIsFlipped] = useState(false);
    const [localContext, setLocalContext] = useState<{
        count: number;
        rareLocation: boolean;
        rareSeason: boolean;
    } | null>(null);
    const [note, setNote] = useState('');
    const [exportState, setExportState] = useState<'idle' | 'saving' | 'saved'>('idle');

    const entry = entries[index];
    const speciesName = speciesInfo.name;
    const ecosystems = getSpeciesEcosystems(speciesInfo);

    useEffect(() => {
        setIndex(initialIndex);
        setIsFlipped(false);
    }, [initialIndex]);

    // Load saved personal field note for this Polaroid
    useEffect(() => {
        if (!entry) return;
        try {
            const saved = localStorage.getItem(`polaroid_note_${entry.id}`);
            setNote(saved || '');
        } catch {
            setNote('');
        }
    }, [entry?.id]);

    // Look up empirical sighting count & Rare Location / Rare Season flags at this coordinate & month
    useEffect(() => {
        if (!entry || !entry.lat || !entry.lng) {
            setLocalContext(null);
            return;
        }
        let cancelled = false;
        const d = new Date(entry.timestamp);
        const month = d.getMonth() + 1;
        const API_BASE =
            process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';
        fetch(
            `${API_BASE}/parks/checklist?lat=${entry.lat}&lng=${entry.lng}&month=${month}`
        )
            .then((r) => r.json())
            .then((data) => {
                if (cancelled) return;
                const match = (data.species || []).find(
                    (x: any) => x.name === speciesName
                );
                if (match) {
                    setLocalContext({
                        count: match.count || 0,
                        rareLocation: Boolean(match.rare_location),
                        rareSeason: Boolean(match.rare_season),
                    });
                } else {
                    setLocalContext({
                        count: 0,
                        rareLocation: true,
                        rareSeason: false,
                    });
                }
            })
            .catch(() => {
                if (!cancelled) setLocalContext(null);
            });
        return () => {
            cancelled = true;
        };
    }, [entry?.id, entry?.lat, entry?.lng, speciesName]);

    // Keyboard navigation
    useEffect(() => {
        const onKey = (e: KeyboardEvent) => {
            if (e.key === 'Escape') {
                e.stopPropagation();
                onClose();
            } else if (e.key === 'ArrowLeft' && index > 0) {
                setIndex((i) => i - 1);
                setIsFlipped(false);
            } else if (e.key === 'ArrowRight' && index < entries.length - 1) {
                setIndex((i) => i + 1);
                setIsFlipped(false);
            }
        };
        window.addEventListener('keydown', onKey);
        return () => window.removeEventListener('keydown', onKey);
    }, [index, entries.length, onClose]);

    if (!entry) return null;

    const dt = new Date(entry.timestamp);
    const stamp = formatLocationStamp(entry.lat, entry.lng, parks);
    const season = getSeasonName(dt);
    const timeOfDay = getTimeOfDay(dt);
    const hasCoords = Boolean(entry.lat && entry.lng);
    const isLifelistFirst = index === entries.length - 1; // entries sorted newest first

    const handleNoteChange = (val: string) => {
        setNote(val);
        try {
            localStorage.setItem(`polaroid_note_${entry.id}`, val);
        } catch {}
    };

    const statusBadgeClass =
        speciesInfo.category === 'Introduced'
            ? 'bg-[#C84B31] text-[#FBF8F1]'
            : speciesInfo.category === 'Domestic'
            ? 'bg-[#EAE3D2] text-[#162A20]'
            : 'bg-[#234733] text-[#F4DE9B]';

    const statusLabel =
        speciesInfo.category === 'Introduced'
            ? 'Introduced / Invasive'
            : speciesInfo.category === 'Domestic'
            ? 'Domestic Companion'
            : 'Native Wildlife';

    return (
        <div
            className="fixed inset-0 z-[1700] bg-[#162A20]/85 backdrop-blur-xs flex items-center justify-center p-4"
            onClick={(e) => {
                e.stopPropagation();
                onClose();
            }}
        >
            <div
                className="w-full max-w-lg space-y-3"
                onClick={(e) => e.stopPropagation()}
            >
                {/* Top Controls */}
                <div className="flex items-center justify-between gap-2">
                    <button
                        onClick={onClose}
                        className="tactile-btn px-3.5 py-1.5 rounded-full bg-[#FBF8F1] hover:bg-[#F4DE9B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 cursor-pointer"
                    >
                        <X size={14} />
                        <span>Back to Card</span>
                    </button>

                    <div className="flex items-center gap-2">
                        {entries.length > 1 && (
                            <div className="flex items-center gap-1 bg-[#FBF8F1] border-2 border-[#162A20] rounded-full px-2 py-1">
                                <button
                                    onClick={() => {
                                        setIndex((i) => Math.max(0, i - 1));
                                        setIsFlipped(false);
                                    }}
                                    disabled={index === 0}
                                    className="disabled:opacity-30 text-[#162A20] cursor-pointer disabled:cursor-not-allowed"
                                >
                                    <ChevronLeft size={14} />
                                </button>
                                <span className="font-mono-tech text-[10px] font-extrabold px-1 text-[#162A20]">
                                    {index + 1}/{entries.length}
                                </span>
                                <button
                                    onClick={() => {
                                        setIndex((i) => Math.min(entries.length - 1, i + 1));
                                        setIsFlipped(false);
                                    }}
                                    disabled={index >= entries.length - 1}
                                    className="disabled:opacity-30 text-[#162A20] cursor-pointer disabled:cursor-not-allowed"
                                >
                                    <ChevronRight size={14} />
                                </button>
                            </div>
                        )}

                        <button
                            type="button"
                            disabled={exportState === 'saving'}
                            onClick={async () => {
                                setExportState('saving');
                                try {
                                    await downloadPolaroidSouvenir({
                                        speciesName,
                                        scientificName: speciesInfo.scientific_name,
                                        imageUrl: entry.imageUrl,
                                        stamp,
                                        dateLabel: dt.toLocaleDateString(undefined, {
                                            month: 'short',
                                            day: 'numeric',
                                            year: 'numeric',
                                        }),
                                        season,
                                        timeOfDay,
                                        rarityTier: speciesInfo.encounter_tier,
                                        statusLabel,
                                        rareLocation: localContext?.rareLocation,
                                        rareSeason: localContext?.rareSeason,
                                        note,
                                    });
                                    setExportState('saved');
                                    setTimeout(() => setExportState('idle'), 2000);
                                } catch {
                                    setExportState('idle');
                                }
                            }}
                            className="tactile-btn px-3.5 py-1.5 rounded-full bg-[#E8B84B] hover:bg-[#F4DE9B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 cursor-pointer disabled:opacity-60"
                        >
                            <Download size={13} />
                            <span>
                                {exportState === 'saving'
                                    ? 'Saving...'
                                    : exportState === 'saved'
                                    ? 'Saved!'
                                    : 'Share PNG'}
                            </span>
                        </button>

                        <button
                            onClick={() => setIsFlipped((f) => !f)}
                            className="tactile-btn px-4 py-1.5 rounded-full bg-[#C84B31] text-[#FBF8F1] text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 cursor-pointer"
                        >
                            <RotateCw
                                size={13}
                                className={`transition-transform duration-500 ${
                                    isFlipped ? 'rotate-180' : ''
                                }`}
                            />
                            <span>{isFlipped ? 'Front Photo' : 'Flip Polaroid Back'}</span>
                        </button>
                    </div>
                </div>

                {/* 3D Flippable Polaroid Sheet */}
                <div className="card-flip-scene w-full">
                    <div
                        className={`card-flip-inner grid grid-cols-1 grid-rows-1 ${
                            isFlipped ? 'is-flipped' : ''
                        }`}
                    >
                        {/* ====================================================
                            POLAROID FRONT: FULL PHOTO + CLASSIC BOTTOM CAPTION
                           ==================================================== */}
                        <div
                            onClick={() => setIsFlipped(true)}
                            title="Click to flip Polaroid over and view sighting stamps"
                            className={`card-flip-face col-start-1 row-start-1 bg-[#FBF8F1] p-4 pb-5 rounded-2xl border-2 border-[#162A20] tactile-shadow-lg cursor-pointer ${
                                isFlipped ? 'pointer-events-none' : ''
                            }`}
                        >
                            <div className="aspect-square w-full bg-[#162A20] rounded-xl overflow-hidden border-2 border-[#162A20] relative">
                                {entry.imageUrl ? (
                                    <img
                                        src={entry.imageUrl}
                                        alt={`${speciesName} sighting`}
                                        className="w-full h-full object-cover"
                                    />
                                ) : (
                                    <div className="w-full h-full flex items-center justify-center bg-[#F7F3E8] p-8">
                                        <img
                                            src={speciesIconUrl(speciesName)}
                                            alt={speciesName}
                                            className="w-40 h-40 object-contain cutout-animal-art"
                                        />
                                    </div>
                                )}

                                <span className="absolute top-3 left-3 px-2.5 py-1 rounded-full bg-[#162A20]/85 text-[#F4DE9B] font-mono-tech text-[10px] font-extrabold uppercase border border-[#F4DE9B]/40">
                                    SIGHTING #{index + 1}
                                </span>
                                <span className="absolute top-3 right-3 px-2.5 py-1 rounded-full bg-[#FBF8F1]/95 text-[#162A20] font-mono-tech text-[10px] font-extrabold uppercase border border-[#162A20]">
                                    ↻ Tap to Flip
                                </span>
                            </div>

                            {/* Classic White/Parchment Polaroid Bottom Strip */}
                            <div className="mt-4 pt-3 border-t-2 border-dashed border-[#162A20]/20 space-y-2">
                                <div className="flex items-start justify-between gap-2">
                                    <div>
                                        <h3 className="font-editorial text-2xl text-[#162A20] leading-none">
                                            {speciesName}
                                        </h3>
                                        <p className="font-mono-tech text-[11px] font-bold text-[#C84B31] uppercase tracking-wider mt-1 flex items-center gap-1">
                                            <MapPin size={12} />
                                            <span>{stamp}</span>
                                        </p>
                                    </div>

                                    <div className="text-right font-mono-tech text-[11px] text-[#5A655E] shrink-0">
                                        <p className="font-extrabold text-[#162A20]">
                                            {dt.toLocaleDateString(undefined, {
                                                month: 'short',
                                                day: 'numeric',
                                                year: 'numeric',
                                            })}
                                        </p>
                                        <p className="text-[10px]">
                                            {season} · {timeOfDay}
                                        </p>
                                    </div>
                                </div>

                                <div className="flex flex-wrap items-center gap-1.5 pt-1">
                                    <span
                                        className={`px-2 py-0.5 rounded-full border border-[#162A20] font-mono-tech text-[9px] font-extrabold uppercase ${statusBadgeClass}`}
                                    >
                                        {statusLabel}
                                    </span>
                                    <span
                                        className={`px-2 py-0.5 rounded-full border font-mono-tech text-[9px] font-extrabold uppercase ${getEncounterTierBadgeClass(
                                            speciesInfo.encounter_tier
                                        )}`}
                                    >
                                        {speciesInfo.encounter_tier || 'Abundant'}
                                    </span>
                                    {localContext?.rareLocation && (
                                        <span className="px-2 py-0.5 rounded-full border border-[#C84B31] bg-[#F5DFD8] text-[#A83820] font-mono-tech text-[9px] font-extrabold uppercase">
                                            Rare Location
                                        </span>
                                    )}
                                    {localContext?.rareSeason && (
                                        <span className="px-2 py-0.5 rounded-full border border-[#162A20] bg-[#F4DE9B] text-[#7A4B08] font-mono-tech text-[9px] font-extrabold uppercase">
                                            Rare Season
                                        </span>
                                    )}
                                    {isLifelistFirst && (
                                        <span className="px-2 py-0.5 rounded-full border border-[#162A20] bg-[#FBF8F1] text-[#C84B31] font-mono-tech text-[9px] font-extrabold uppercase">
                                            ★ Lifelist #1
                                        </span>
                                    )}
                                </div>
                            </div>
                        </div>

                        {/* ====================================================
                            POLAROID BACK: MINI MAP, STAMPS & PINS, FIELD NOTE
                           ==================================================== */}
                        <div
                            className={`card-flip-face card-flip-face-back col-start-1 row-start-1 bg-[#FBF8F1] p-5 rounded-2xl border-2 border-[#162A20] tactile-shadow-lg flex flex-col justify-between gap-3.5 ${
                                !isFlipped ? 'pointer-events-none' : ''
                            }`}
                        >
                            {/* Back Header */}
                            <div className="flex items-center justify-between border-b-2 border-[#162A20]/15 pb-2.5">
                                <div>
                                    <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] block">
                                        FIELD PRINT BACK · #{index + 1}
                                    </span>
                                    <h3 className="font-editorial text-2xl text-[#162A20] leading-none">
                                        {speciesName}
                                    </h3>
                                </div>
                                <div className="flex items-center gap-1">
                                    {ecosystems.map((eMeta) => (
                                        <BiomeIconBadge
                                            key={eMeta.id}
                                            ecosystem={eMeta}
                                            size="sm"
                                        />
                                    ))}
                                </div>
                            </div>

                            {/* Mini Sighting Map with Pika Pin */}
                            {hasCoords ? (
                                <PolaroidMiniMap
                                    lat={entry.lat as number}
                                    lng={entry.lng as number}
                                />
                            ) : (
                                <div className="h-24 rounded-xl bg-[#F7F3E8] border-2 border-dashed border-[#162A20]/30 flex items-center justify-center font-mono-tech text-[11px] font-bold text-[#5A655E]">
                                    No GPS coordinates attached to this sighting
                                </div>
                            )}

                            {/* Ink Stamps & Collector Pins Grid */}
                            <div className="grid grid-cols-2 gap-2">
                                <div className="bg-[#F7F3E8] p-2.5 rounded-xl border border-[#162A20]">
                                    <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-wider text-[#5A655E] flex items-center gap-1">
                                        <MapPin size={10} className="text-[#C84B31]" />
                                        Passport Stamp
                                    </span>
                                    <p className="font-mono-tech text-[11px] font-extrabold text-[#162A20] truncate mt-0.5">
                                        {stamp}
                                    </p>
                                </div>

                                <div className="bg-[#F7F3E8] p-2.5 rounded-xl border border-[#162A20]">
                                    <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-wider text-[#5A655E] flex items-center gap-1">
                                        <Sparkles size={10} className="text-[#C84B31]" />
                                        Local Sightings
                                    </span>
                                    <p className="font-mono-tech text-[11px] font-extrabold text-[#162A20] mt-0.5">
                                        {localContext
                                            ? localContext.count > 0
                                                ? `${localContext.count} logged nearby`
                                                : 'Uncharted here'
                                            : hasCoords
                                            ? 'Checking area...'
                                            : speciesInfo.encounter_tier || 'Abundant'}
                                    </p>
                                </div>

                                <div className="bg-[#F7F3E8] p-2.5 rounded-xl border border-[#162A20]">
                                    <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-wider text-[#5A655E] flex items-center gap-1">
                                        <Calendar size={10} className="text-[#234733]" />
                                        Date &amp; Season
                                    </span>
                                    <p className="font-mono-tech text-[11px] font-extrabold text-[#162A20] mt-0.5">
                                        {dt.toLocaleDateString()} · {season}
                                    </p>
                                </div>

                                <div className="bg-[#F7F3E8] p-2.5 rounded-xl border border-[#162A20]">
                                    <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-wider text-[#5A655E] flex items-center gap-1">
                                        <Clock size={10} className="text-[#234733]" />
                                        Time &amp; OOGWAY ID
                                    </span>
                                    <p className="font-mono-tech text-[11px] font-extrabold text-[#162A20] mt-0.5 flex items-center gap-1">
                                        <span>{timeOfDay}</span>
                                        {typeof entry.confidence === 'number' ? (
                                            <span className="text-[#234733]">
                                                · {Math.round(entry.confidence * 100)}%
                                            </span>
                                        ) : entry.verified ? (
                                            <CheckCircle
                                                size={11}
                                                className="text-[#234733]"
                                            />
                                        ) : null}
                                    </p>
                                </div>
                            </div>

                            {/* Pin Badges */}
                            <div className="flex flex-wrap items-center gap-1.5">
                                <span
                                    className={`px-2.5 py-0.5 rounded-full border border-[#162A20] font-mono-tech text-[10px] font-extrabold uppercase ${statusBadgeClass}`}
                                >
                                    {statusLabel}
                                </span>
                                {localContext?.rareLocation && (
                                    <span className="px-2.5 py-0.5 rounded-full border border-[#C84B31] bg-[#F5DFD8] text-[#A83820] font-mono-tech text-[10px] font-extrabold uppercase">
                                        Rare Location
                                    </span>
                                )}
                                {localContext?.rareSeason && (
                                    <span className="px-2.5 py-0.5 rounded-full border border-[#162A20] bg-[#F4DE9B] text-[#7A4B08] font-mono-tech text-[10px] font-extrabold uppercase">
                                        Rare Season ({season})
                                    </span>
                                )}
                                {isLifelistFirst && (
                                    <span className="px-2.5 py-0.5 rounded-full border border-[#162A20] bg-[#F4DE9B] text-[#162A20] font-mono-tech text-[10px] font-extrabold uppercase inline-flex items-center gap-1">
                                        <Award size={11} className="text-[#C84B31]" />
                                        First Lifelist Capture
                                    </span>
                                )}
                            </div>

                            {/* Personal Handwritten-Style Field Note */}
                            <div>
                                <label className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E] block mb-1">
                                    Personal Field Note
                                </label>
                                <textarea
                                    rows={2}
                                    value={note}
                                    onChange={(e) => handleNoteChange(e.target.value)}
                                    placeholder="Jot trail notes, weather, or behavior observed..."
                                    className="w-full px-3 py-2 rounded-xl bg-[#F7F3E8] border-2 border-[#162A20] text-xs font-medium text-[#162A20] placeholder:text-[#5A655E]/70 focus:outline-none focus:bg-white resize-none"
                                />
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
}
