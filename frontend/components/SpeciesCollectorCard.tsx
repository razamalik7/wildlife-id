'use client';

import { useState, useEffect } from 'react';
import {
    MapPin,
    CheckCircle,
    Globe,
    Dna,
    Users,
    ExternalLink,
    RotateCw,
    Camera,
    Calendar,
    ChevronDown,
    ChevronUp,
    ChevronLeft,
    ChevronRight,
    X,
    Award,
} from 'lucide-react';
import Link from 'next/link';
import dynamic from 'next/dynamic';
import { useApp, SpeciesInfo } from '@/lib/AppContext';
import SpotInkBackdrop from '@/components/SpotInkBackdrop';
import WhereToSee from '@/components/WhereToSee';
import PolaroidLightbox from '@/components/PolaroidLightbox';
import { BiomeIcon } from '@/components/FieldIcons';
import { computeSpeciesMastery } from '@/lib/mastery';
import { speciesIconUrl } from '@/lib/species';
import {
    getSpeciesEcosystem,
    getSpeciesEcosystems,
    getEncounterTierBadgeClass,
    formatLocationStamp,
    ParkRecord,
} from '@/lib/ecosystems';

const SpeciesMap = dynamic(() => import('@/components/SpeciesMap'), {
    ssr: false,
});

const MONTHS = ['J', 'F', 'M', 'A', 'M', 'J', 'J', 'A', 'S', 'O', 'N', 'D'];
const POLAROIDS_PER_PAGE = 3;

interface SpeciesCollectorCardProps {
    speciesInfo: SpeciesInfo;
    plateNum: string;
    initialTab?: 'map' | 'where' | 'taxonomy' | 'social';
    initialFlipped?: boolean;
    initialOpenDrawer?: boolean;
    onClose?: () => void;
    isModal?: boolean;
}

export default function SpeciesCollectorCard({
    speciesInfo,
    plateNum,
    initialTab = 'map',
    initialFlipped = false,
    initialOpenDrawer = false,
    onClose,
}: SpeciesCollectorCardProps) {
    const { anidex, location, isUnlocked } = useApp();
    const [isFlipped, setIsFlipped] = useState(initialFlipped);
    const [openDrawerTab, setOpenDrawerTab] = useState<
        'map' | 'where' | 'taxonomy' | 'social' | null
    >(initialOpenDrawer ? initialTab : null);
    const [polaroidPage, setPolaroidPage] = useState(0);
    const [selectedPolaroidIdx, setSelectedPolaroidIdx] = useState<number | null>(null);
    const [parks, setParks] = useState<ParkRecord[]>([]);
    const [localEntries, setLocalEntries] = useState<any[]>([]);

    const speciesName = speciesInfo.name;
    const unlocked = isUnlocked(speciesName);
    const entries = anidex.filter((e) => e.name === speciesName);

    useEffect(() => {
        setIsFlipped(initialFlipped);
        setPolaroidPage(0);
        setSelectedPolaroidIdx(null);
    }, [initialFlipped, speciesName]);

    useEffect(() => {
        setOpenDrawerTab(initialOpenDrawer ? initialTab : null);
    }, [initialOpenDrawer, initialTab, speciesName]);

    useEffect(() => {
        fetch('/parks.json')
            .then((r) => r.json())
            .then((data) => setParks(data))
            .catch(() => {});
    }, []);

    useEffect(() => {
        try {
            const raw = localStorage.getItem('local_observations');
            if (raw) {
                const parsed = JSON.parse(raw);
                const matching = parsed
                    .filter((o: any) => o.common_name === speciesName)
                    .map((o: any) => ({
                        id: String(o.id),
                        name: o.common_name,
                        timestamp: new Date(o.created_at),
                        imageUrl: o.image_url,
                        verified: true,
                        confidence: o.confidence,
                        lat: o.lat,
                        lng: o.lng,
                    }));
                setLocalEntries(matching);
            }
        } catch {}
    }, [speciesName]);

    const allSpeciesEntries = [
        ...entries,
        ...localEntries.filter(
            (le) =>
                !entries.some(
                    (e) =>
                        Math.abs(
                            new Date(e.timestamp).getTime() -
                                new Date(le.timestamp).getTime()
                        ) < 5000
                )
        ),
    ];
    const latestEntry = allSpeciesEntries[0];
    const eco = getSpeciesEcosystem(speciesInfo);
    const ecosystems = getSpeciesEcosystems(speciesInfo);

    const totalPages = Math.max(
        1,
        Math.ceil(allSpeciesEntries.length / POLAROIDS_PER_PAGE)
    );
    const safePage = Math.min(polaroidPage, totalPages - 1);
    const pageStart = safePage * POLAROIDS_PER_PAGE;
    const pageEntries = allSpeciesEntries.slice(
        pageStart,
        pageStart + POLAROIDS_PER_PAGE
    );

    const observations = allSpeciesEntries
        .map((e) => ({
            lat: e.lat || 0,
            lng: e.lng || 0,
            date: new Date(e.timestamp),
        }))
        .filter((o) => o.lat !== 0);

    const activeMonths = new Set(
        allSpeciesEntries.map((e) => new Date(e.timestamp).getMonth())
    );
    const stampedLocations = new Set(
        allSpeciesEntries
            .filter((e) => e.lat && e.lng)
            .map((e) => formatLocationStamp(e.lat, e.lng, parks))
    );
    const mastery = computeSpeciesMastery(allSpeciesEntries, parks);

    const funFacts =
        speciesInfo.fun_facts && speciesInfo.fun_facts.length > 0
            ? speciesInfo.fun_facts.slice(0, 3)
            : speciesInfo.description
            ? [speciesInfo.description]
            : [];

    const encounterTier = speciesInfo.encounter_tier || 'Abundant';
    const zoneLabel = speciesInfo.zone || 'Forest Floor';
    const activityWindow = speciesInfo.activity_window || 'Diurnal';

    const getIUCNStyle = (status?: string) => {
        switch (status) {
            case 'Least Concern':
                return 'bg-[#234733] text-[#F4DE9B]';
            case 'Near Threatened':
                return 'bg-[#E8B84B] text-[#162A20]';
            case 'Vulnerable':
            case 'Endangered':
            case 'Critically Endangered':
                return 'bg-[#C84B31] text-[#FBF8F1]';
            default:
                return 'bg-[#EAE3D2] text-[#162A20]';
        }
    };

    const toggleDrawerTab = (tab: 'map' | 'where' | 'taxonomy' | 'social') => {
        setOpenDrawerTab((prev) => (prev === tab ? null : tab));
    };

    return (
        <div className="w-full space-y-3">
            {/* Top Bar */}
            <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                    {onClose && (
                        <button
                            onClick={onClose}
                            className="tactile-btn px-3.5 py-1.5 rounded-full bg-[#FBF8F1] hover:bg-[#F4DE9B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 cursor-pointer"
                        >
                            <X size={14} />
                            <span>Close Card</span>
                        </button>
                    )}
                </div>

                <div className="flex items-center gap-2.5 ml-auto">
                    <button
                        onClick={() => setIsFlipped(!isFlipped)}
                        className={`tactile-btn px-4 py-2 rounded-full text-xs font-extrabold uppercase tracking-wider flex items-center gap-2 cursor-pointer ${
                            isFlipped
                                ? 'bg-[#162A20] text-[#F4DE9B]'
                                : 'bg-[#C84B31] text-[#FBF8F1]'
                        }`}
                    >
                        <RotateCw
                            size={15}
                            className={`transition-transform duration-500 ${
                                isFlipped ? 'rotate-180' : ''
                            }`}
                        />
                        <span>
                            {isFlipped
                                ? 'Flip to Front: Species Field Guide'
                                : `Flip to Polaroid Wall (${allSpeciesEntries.length})`}
                        </span>
                    </button>
                </div>
            </div>

            {/* ============================================================
                FIXED-PROPORTION 3D COLLECTOR CARD (FRONT SPECIMEN <-> BACK POLAROIDS)
               ============================================================ */}
            <div className="card-flip-scene w-full">
                <div
                    className={`card-flip-inner grid grid-cols-1 grid-rows-1 ${
                        isFlipped ? 'is-flipped' : ''
                    }`}
                >
                    {/* ------------------------------------------------------------
                        FRONT FACE: SPECIMEN PLATE & FIELD DOSSIER
                       ------------------------------------------------------------ */}
                    <div
                        className={`card-flip-face col-start-1 row-start-1 bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow-lg overflow-hidden flex flex-col md:h-[580px] ${
                            mastery.isMastered ? 'plate-mastered-gold' : ''
                        } ${
                            isFlipped ? 'pointer-events-none' : ''
                        }`}
                    >
                        {/* Top Collector Plate Registration Bar + Top-Right Personal Mastery Counter */}
                        <div className="bg-[#162A20] text-[#F4DE9B] px-5 py-2.5 flex flex-wrap items-center justify-between gap-2 border-b-2 border-[#162A20] shrink-0">
                            <div className="flex items-center gap-2.5">
                                <span
                                    className={`font-mono-tech text-[11px] font-extrabold uppercase tracking-wider px-2.5 py-0.5 rounded-full border ${getEncounterTierBadgeClass(
                                        encounterTier
                                    )}`}
                                >
                                    {encounterTier}
                                </span>
                                <span className="font-mono-tech text-xs font-bold uppercase tracking-wider">
                                    {unlocked
                                        ? '✓ INKED SPECIMEN'
                                        : 'UN-INKED SPECIMEN'}
                                </span>
                                {mastery.isMastered && (
                                    <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider px-2 py-0.5 rounded-full bg-[#E8B84B] text-[#162A20] border border-[#FBF8F1] inline-flex items-center gap-1">
                                        ★ MASTERED
                                    </span>
                                )}
                            </div>

                            <div className="flex items-center gap-3">
                                <span
                                    title="Your seasonal & park mastery for this species"
                                    className="px-2.5 py-0.5 rounded-full bg-[#234733] border border-[#F4DE9B]/40 font-mono-tech text-[11px] font-extrabold text-[#F4DE9B]"
                                >
                                    {activeMonths.size}/12 Mo · {stampedLocations.size}{' '}
                                    {stampedLocations.size === 1 ? 'Place' : 'Places'}
                                </span>

                                <button
                                    onClick={() => setIsFlipped(true)}
                                    className="font-mono-tech text-[11px] font-extrabold uppercase tracking-wider text-[#F4DE9B] hover:text-white flex items-center gap-1.5 underline cursor-pointer"
                                >
                                    <RotateCw size={13} />
                                    <span>Flip to Polaroids →</span>
                                </button>
                            </div>
                        </div>

                        {/* Specimen Plate Body */}
                        <div className="flex-1 min-h-0 grid grid-cols-1 md:grid-cols-12">
                            {/* Left 5 Cols: Clickable Artwork Panel */}
                            <div
                                onClick={() => setIsFlipped(true)}
                                title="Click artwork to flip card to Polaroid Wall"
                                className="md:col-span-5 relative min-h-[260px] p-5 flex flex-col justify-between border-b-2 md:border-b-0 md:border-r-2 border-[#162A20] cursor-pointer group overflow-hidden"
                            >
                                <div className="absolute inset-0">
                                    {unlocked ? (
                                        <SpotInkBackdrop
                                            ecosystemId={eco.id}
                                            variant="cover"
                                            className="w-full h-full object-cover"
                                        />
                                    ) : (
                                        <div className="w-full h-full parchment-dots" />
                                    )}
                                </div>

                                <div className="relative z-10 flex items-center justify-between gap-2">
                                    <span className="px-2.5 py-1 rounded-full bg-[#FBF8F1] border-2 border-[#162A20] font-mono-tech text-[10px] font-extrabold uppercase text-[#162A20] tactile-shadow-sm inline-flex items-center gap-1.5">
                                        <BiomeIcon id={eco.id} size={13} />
                                        <span>{eco.name}</span>
                                    </span>
                                    <span className="px-2.5 py-1 rounded-full bg-[#162A20]/85 text-[#F4DE9B] font-mono-tech text-[10px] font-bold uppercase opacity-95 group-hover:bg-[#C84B31] group-hover:text-white transition-colors">
                                        ↻ Tap to Flip
                                    </span>
                                </div>

                                <div className="relative z-10 my-2 flex items-center justify-center">
                                    <img
                                        src={speciesIconUrl(speciesName)}
                                        alt={speciesName}
                                        className={`h-48 sm:h-56 w-auto object-contain transition-transform duration-300 group-hover:scale-105 ${
                                            unlocked
                                                ? 'cutout-animal-art'
                                                : 'woodcut-ghost-art'
                                        }`}
                                        onError={(e) => {
                                            const img = e.target as HTMLImageElement;
                                            if (!img.src.endsWith('/icons/default.png')) {
                                                img.src = '/icons/default.png';
                                            }
                                        }}
                                    />
                                </div>

                                <div className="relative z-10 flex items-center justify-between text-[10px] font-mono-tech font-bold">
                                    <span className="px-2.5 py-0.5 rounded bg-[#FBF8F1]/90 border border-[#162A20] text-[#162A20]">
                                        {speciesInfo.taxonomy?.class || 'Fauna'} ·{' '}
                                        {speciesInfo.taxonomy?.family || 'Wild'}
                                    </span>
                                    {allSpeciesEntries.length > 0 && (
                                        <span className="px-2.5 py-0.5 rounded bg-[#F4DE9B] border border-[#162A20] text-[#162A20] font-extrabold">
                                            📷 {allSpeciesEntries.length} on Back
                                        </span>
                                    )}
                                </div>
                            </div>

                            {/* Right 7 Cols: Field Dossier (Badges, Name, Pulse Strip, 3 Fun Facts, Footer) */}
                            <div className="md:col-span-7 p-5 sm:p-6 flex flex-col justify-between bg-[#FBF8F1] min-h-0">
                                <div className="min-h-0 flex flex-col">
                                    {/* Top Classification & Biome Badges */}
                                    <div className="flex flex-wrap gap-1.5 mb-2.5">
                                        <span
                                            className={`text-[10px] font-mono-tech font-extrabold px-2.5 py-0.5 rounded-full border-2 border-[#162A20] tactile-shadow-sm ${
                                                speciesInfo.category === 'Introduced'
                                                    ? 'bg-[#C84B31] text-[#FBF8F1]'
                                                    : speciesInfo.category === 'Domestic'
                                                    ? 'bg-[#EAE3D2] text-[#162A20]'
                                                    : 'bg-[#F4DE9B] text-[#162A20]'
                                            }`}
                                        >
                                            {speciesInfo.category === 'Introduced'
                                                ? 'INTRODUCED / INVASIVE'
                                                : speciesInfo.category === 'Domestic'
                                                ? 'DOMESTIC'
                                                : 'NATIVE'}
                                        </span>

                                        {speciesInfo.iucn && (
                                            <span
                                                className={`text-[10px] font-mono-tech font-extrabold px-2.5 py-0.5 rounded-full border-2 border-[#162A20] tactile-shadow-sm ${getIUCNStyle(
                                                    speciesInfo.iucn
                                                )}`}
                                            >
                                                IUCN: {speciesInfo.iucn.toUpperCase()}
                                            </span>
                                        )}

                                        {ecosystems.map((eMeta) => (
                                            <Link
                                                key={eMeta.id}
                                                href={`/anidex?ecosystem=${eMeta.id}`}
                                                onClick={onClose}
                                                className="text-[10px] font-mono-tech font-extrabold px-2.5 py-0.5 rounded-full border-2 border-[#162A20] bg-[#F7F3E8] hover:bg-[#F4DE9B] text-[#162A20] tactile-shadow-sm inline-flex items-center gap-1"
                                            >
                                                <BiomeIcon id={eMeta.id} size={12} />
                                                <span>{eMeta.shortName} →</span>
                                            </Link>
                                        ))}
                                    </div>

                                    {/* Species Title + Scientific Name */}
                                    <div>
                                        <h1 className="font-editorial text-3xl sm:text-4xl text-[#162A20] leading-none">
                                            {speciesName}
                                        </h1>
                                        {speciesInfo.scientific_name && (
                                            <p className="font-mono-tech text-xs sm:text-sm italic text-[#C84B31] font-bold mt-1">
                                                {speciesInfo.scientific_name}
                                            </p>
                                        )}
                                    </div>

                                    {/* Field Pulse Strip (3 Mini Stats Directly Below Name Lines) */}
                                    <div className="grid grid-cols-3 gap-2 mt-3">
                                        <div className="bg-[#F7F3E8] border-2 border-[#162A20] rounded-xl px-3 py-2 tactile-shadow-sm">
                                            <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-widest text-[#5A655E] block">
                                                Rarity
                                            </span>
                                            <span
                                                className={`inline-block mt-1 px-2 py-0.5 rounded-full border font-mono-tech text-[10px] font-extrabold uppercase tracking-wider ${getEncounterTierBadgeClass(
                                                    encounterTier
                                                )}`}
                                            >
                                                {encounterTier}
                                            </span>
                                        </div>

                                        <div className="bg-[#F7F3E8] border-2 border-[#162A20] rounded-xl px-3 py-2 tactile-shadow-sm">
                                            <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-widest text-[#5A655E] block">
                                                Zone
                                            </span>
                                            <span className="font-mono-tech text-xs font-extrabold text-[#162A20] block mt-0.5 truncate">
                                                {zoneLabel}
                                            </span>
                                        </div>

                                        <div className="bg-[#F7F3E8] border-2 border-[#162A20] rounded-xl px-3 py-2 tactile-shadow-sm">
                                            <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-widest text-[#5A655E] block">
                                                Activity
                                            </span>
                                            <span className="font-mono-tech text-xs font-extrabold text-[#162A20] block mt-0.5">
                                                {activityWindow}
                                            </span>
                                        </div>
                                    </div>

                                    {/* 3 Naturalist Fun Fact Bars */}
                                    {funFacts.length > 0 && (
                                        <div className="space-y-2 mt-3">
                                            {funFacts.map((fact, idx) => (
                                                <div
                                                    key={idx}
                                                    className="bg-[#F7F3E8] px-3 py-2.5 rounded-xl border-2 border-[#162A20] flex items-start gap-2.5"
                                                >
                                                    <span className="mt-0.5 w-5 h-5 rounded-full bg-[#162A20] text-[#F4DE9B] font-mono-tech text-[10px] font-extrabold flex items-center justify-center shrink-0">
                                                        {idx + 1}
                                                    </span>
                                                    <p className="text-xs sm:text-[13px] leading-snug text-[#162A20]/90 font-medium">
                                                        {fact}
                                                    </p>
                                                </div>
                                            ))}
                                        </div>
                                    )}
                                </div>

                                <div className="mt-3 pt-3 border-t-2 border-[#162A20]/15 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 shrink-0">
                                    {unlocked && latestEntry ? (
                                        <div className="text-xs min-w-0">
                                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#234733] block">
                                                ✓ LAST STAMPED BY YOU
                                            </span>
                                            <span className="font-extrabold text-[#162A20] truncate block">
                                                {new Date(
                                                    latestEntry.timestamp
                                                ).toLocaleDateString()}{' '}
                                                ·{' '}
                                                {formatLocationStamp(
                                                    latestEntry.lat,
                                                    latestEntry.lng,
                                                    parks
                                                )}
                                            </span>
                                        </div>
                                    ) : (
                                        <div className="text-xs min-w-0">
                                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#C84B31] block">
                                                UN-INKED SPECIMEN · TOP HOTSPOT
                                            </span>
                                            <span className="font-extrabold text-[#162A20] truncate block">
                                                {speciesInfo.hotspots?.[0] || eco.description}
                                            </span>
                                        </div>
                                    )}

                                    <button
                                        onClick={() => setIsFlipped(true)}
                                        className="tactile-btn px-3.5 py-2 rounded-full bg-[#F4DE9B] hover:bg-[#E8B84B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 self-start sm:self-auto cursor-pointer shrink-0"
                                    >
                                        <RotateCw size={13} />
                                        <span>Polaroid Wall ({allSpeciesEntries.length})</span>
                                    </button>
                                </div>
                            </div>
                        </div>
                    </div>

                    {/* ------------------------------------------------------------
                        BACK FACE: PAGINATED POLAROID WALL (SAME FIXED HEIGHT)
                       ------------------------------------------------------------ */}
                    <div
                        className={`card-flip-face card-flip-face-back col-start-1 row-start-1 bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow-lg overflow-hidden flex flex-col md:h-[580px] ${
                            mastery.isMastered ? 'plate-mastered-gold' : ''
                        } ${
                            !isFlipped ? 'pointer-events-none' : ''
                        }`}
                    >
                        {/* Reverse Card Header Strip */}
                        <div className="bg-[#162A20] text-[#F4DE9B] px-5 py-2.5 flex flex-wrap items-center justify-between gap-2 border-b-2 border-[#162A20] shrink-0">
                            <div className="flex items-center gap-3">
                                <img
                                    src={speciesIconUrl(speciesName)}
                                    alt={speciesName}
                                    className="w-9 h-9 object-contain bg-[#FBF8F1] rounded-lg border border-[#F4DE9B] p-0.5"
                                />
                                <div>
                                    <div className="flex items-center gap-2">
                                        <span
                                            className={`font-mono-tech text-[10px] font-extrabold uppercase tracking-wider px-2 py-0.5 rounded-full border ${getEncounterTierBadgeClass(
                                                encounterTier
                                            )}`}
                                        >
                                            {encounterTier}
                                        </span>
                                        <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31]">
                                            REVERSE SIDE
                                        </span>
                                    </div>
                                    <h2 className="font-editorial text-xl sm:text-2xl text-[#FBF8F1] leading-none mt-0.5">
                                        {speciesName} · Personal Polaroid Wall
                                    </h2>
                                </div>
                            </div>

                            <div className="flex items-center gap-2">
                                <Link
                                    href="/"
                                    onClick={onClose}
                                    className="tactile-btn px-3 py-1.5 rounded-full bg-[#C84B31] text-[#FBF8F1] text-[11px] font-extrabold uppercase tracking-wider flex items-center gap-1"
                                >
                                    <Camera size={12} />
                                    <span>+ Log Sighting</span>
                                </Link>
                                <button
                                    onClick={() => setIsFlipped(false)}
                                    className="tactile-btn px-3.5 py-1.5 rounded-full bg-[#F4DE9B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 cursor-pointer"
                                >
                                    <RotateCw size={13} />
                                    <span>← Flip Back</span>
                                </button>
                            </div>
                        </div>

                        {/* 12-Month Seasonal Sightings Calendar Strip */}
                        <div className="bg-[#F7F3E8] px-5 py-2 border-b-2 border-[#162A20] flex flex-col sm:flex-row sm:items-center justify-between gap-2 shrink-0">
                            <div className="flex items-center gap-2">
                                <Calendar size={14} className="text-[#C84B31]" />
                                <span className="font-mono-tech text-[11px] font-extrabold uppercase tracking-wider text-[#162A20]">
                                    Seasonal Sightings ({allSpeciesEntries.length} Photo
                                    {allSpeciesEntries.length === 1 ? '' : 's'}) · Click a
                                    Polaroid to Inspect Stamps
                                </span>
                            </div>

                            <div className="grid grid-cols-12 gap-1 w-full sm:w-auto sm:min-w-[300px]">
                                {MONTHS.map((m, idx) => {
                                    const seenInMonth = activeMonths.has(idx);
                                    return (
                                        <div
                                            key={idx}
                                            title={
                                                seenInMonth
                                                    ? 'Spotted in this month!'
                                                    : 'Not yet spotted in this month'
                                            }
                                            className={`py-0.5 rounded text-center font-mono-tech text-[10px] font-extrabold border border-[#162A20] ${
                                                seenInMonth
                                                    ? 'bg-[#C84B31] text-[#FBF8F1]'
                                                    : 'bg-[#EAE3D2] text-[#5A655E]'
                                            }`}
                                        >
                                            {m}
                                        </div>
                                    );
                                })}
                            </div>
                        </div>

                        {/* Back-of-Card Specimen Mastery Stamps (4/4 -> Gold Plate) */}
                        <div className="bg-[#FBF8F1] px-5 py-2 border-b-2 border-[#162A20] flex flex-wrap items-center justify-between gap-2 shrink-0">
                            <div className="flex items-center gap-1.5">
                                <Award
                                    size={14}
                                    className={
                                        mastery.isMastered
                                            ? 'text-[#C8962E]'
                                            : 'text-[#C84B31]'
                                    }
                                />
                                <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#162A20]">
                                    Plate Mastery ({mastery.earnedCount}/4)
                                </span>
                                {!mastery.isMastered && (
                                    <span className="font-mono-tech text-[10px] text-[#5A655E] hidden lg:inline">
                                        · Earn all 4 stamps to gild this plate
                                    </span>
                                )}
                            </div>

                            <div className="flex flex-wrap items-center gap-1.5">
                                {mastery.stamps.map((st) => (
                                    <span
                                        key={st.id}
                                        title={`${st.label}: ${st.progressText}`}
                                        className={`px-2 py-0.5 rounded-full border font-mono-tech text-[10px] font-extrabold inline-flex items-center gap-1 ${
                                            st.earned
                                                ? 'bg-[#234733] text-[#F4DE9B] border-[#162A20]'
                                                : 'bg-[#F7F3E8] text-[#5A655E] border-dashed border-[#162A20]/45'
                                        }`}
                                    >
                                        <span>{st.earned ? '✓' : '○'}</span>
                                        <span>{st.label}</span>
                                        {!st.earned && (
                                            <span className="opacity-75">
                                                ({st.progressText})
                                            </span>
                                        )}
                                    </span>
                                ))}
                            </div>
                        </div>

                        {/* Paginated Cork / Linen Polaroid Wall Surface */}
                        <div className="polaroid-wall-surface p-4 sm:p-5 flex-1 min-h-0 flex flex-col justify-between overflow-y-auto">
                            {allSpeciesEntries.length > 0 ? (
                                <>
                                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 items-center my-auto">
                                        {pageEntries.map((entry, idx) => {
                                            const globalIdx = pageStart + idx;
                                            const stamp = formatLocationStamp(
                                                entry.lat,
                                                entry.lng,
                                                parks
                                            );
                                            const tiltClass =
                                                idx % 3 === 0
                                                    ? '-rotate-1'
                                                    : idx % 3 === 1
                                                    ? 'rotate-1'
                                                    : 'rotate-0';
                                            return (
                                                <div
                                                    key={entry.id || globalIdx}
                                                    onClick={() =>
                                                        setSelectedPolaroidIdx(globalIdx)
                                                    }
                                                    role="button"
                                                    tabIndex={0}
                                                    onKeyDown={(e) => {
                                                        if (
                                                            e.key === 'Enter' ||
                                                            e.key === ' '
                                                        ) {
                                                            e.preventDefault();
                                                            setSelectedPolaroidIdx(
                                                                globalIdx
                                                            );
                                                        }
                                                    }}
                                                    className={`group relative bg-[#FBF8F1] p-2.5 pb-3 rounded-xl border-2 border-[#162A20] tactile-shadow transition-transform hover:rotate-0 hover:scale-[1.03] cursor-pointer text-left ${tiltClass}`}
                                                >
                                                    <div className="absolute -top-2 left-1/2 -translate-x-1/2 w-16 h-4 bg-[#F4DE9B]/90 border border-[#162A20]/50 rotate-1 shadow-xs pointer-events-none" />

                                                    <div className="h-44 w-full bg-[#162A20] rounded-lg overflow-hidden border-2 border-[#162A20] relative">
                                                        {entry.imageUrl ? (
                                                            <img
                                                                src={entry.imageUrl}
                                                                alt={`${speciesName} observation`}
                                                                className="w-full h-full object-cover"
                                                            />
                                                        ) : (
                                                            <div className="w-full h-full flex flex-col items-center justify-center bg-[#F7F3E8] p-3">
                                                                <img
                                                                    src={speciesIconUrl(
                                                                        speciesName
                                                                    )}
                                                                    alt={speciesName}
                                                                    className="w-24 h-24 object-contain cutout-animal-art"
                                                                />
                                                            </div>
                                                        )}
                                                        <span className="absolute top-1.5 right-1.5 px-1.5 py-0.5 rounded-full bg-[#162A20]/85 text-[#F4DE9B] font-mono-tech text-[9px] font-extrabold uppercase border border-[#F4DE9B]/40">
                                                            #{globalIdx + 1}
                                                        </span>
                                                        <span className="absolute bottom-1.5 right-1.5 px-2 py-0.5 rounded-full bg-[#FBF8F1]/90 text-[#162A20] font-mono-tech text-[9px] font-extrabold uppercase border border-[#162A20] opacity-0 group-hover:opacity-100 transition-opacity">
                                                            Inspect ↗
                                                        </span>
                                                    </div>

                                                    {/* Classic Polaroid Bottom Caption & Micro-Pin */}
                                                    <div className="mt-2 pt-1.5 border-t border-dashed border-[#162A20]/25 space-y-1">
                                                        <div className="flex items-center justify-between gap-1.5">
                                                            <span className="inline-block font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#C84B31] border border-[#C84B31] px-1.5 py-0.5 rounded bg-[#C84B31]/10 truncate">
                                                                {stamp}
                                                            </span>
                                                            {entry.verified && (
                                                                <span className="font-mono-tech text-[9px] font-extrabold text-[#234733] flex items-center gap-0.5 shrink-0">
                                                                    <CheckCircle size={11} />
                                                                    <span>
                                                                        {speciesInfo.category ===
                                                                        'Introduced'
                                                                            ? 'INV'
                                                                            : 'NAT'}
                                                                    </span>
                                                                </span>
                                                            )}
                                                        </div>

                                                        <div className="flex items-center justify-between text-[10px] font-mono-tech text-[#5A655E]">
                                                            <span>
                                                                {new Date(
                                                                    entry.timestamp
                                                                ).toLocaleDateString(
                                                                    undefined,
                                                                    {
                                                                        month: 'short',
                                                                        day: 'numeric',
                                                                        year: 'numeric',
                                                                    }
                                                                )}
                                                            </span>
                                                            <span className="font-extrabold text-[#162A20] group-hover:text-[#C84B31]">
                                                                Flip Back ↻
                                                            </span>
                                                        </div>
                                                    </div>
                                                </div>
                                            );
                                        })}
                                    </div>

                                    {/* Polaroid Pagination Bar */}
                                    <div className="mt-2 pt-2 border-t border-[#162A20]/15 flex flex-wrap items-center justify-between gap-2 shrink-0">
                                        <span className="font-mono-tech text-[10px] font-bold text-[#5A655E]">
                                            Showing {pageStart + 1}–
                                            {Math.min(
                                                pageStart + pageEntries.length,
                                                allSpeciesEntries.length
                                            )}{' '}
                                            of {allSpeciesEntries.length} sightings
                                        </span>

                                        {totalPages > 1 && (
                                            <div className="flex items-center gap-2">
                                                <button
                                                    onClick={() =>
                                                        setPolaroidPage((p) =>
                                                            Math.max(0, p - 1)
                                                        )
                                                    }
                                                    disabled={safePage === 0}
                                                    className="px-2.5 py-1 rounded-full bg-[#FBF8F1] border border-[#162A20] text-[10px] font-mono-tech font-extrabold text-[#162A20] hover:bg-[#F4DE9B] disabled:opacity-40 flex items-center gap-1 cursor-pointer disabled:cursor-not-allowed"
                                                >
                                                    <ChevronLeft size={12} />
                                                    <span>Prev</span>
                                                </button>

                                                <div className="flex items-center gap-1">
                                                    {Array.from({ length: totalPages }).map(
                                                        (_, pIdx) => (
                                                            <button
                                                                key={pIdx}
                                                                onClick={() =>
                                                                    setPolaroidPage(pIdx)
                                                                }
                                                                aria-label={`Page ${pIdx + 1}`}
                                                                className={`w-2.5 h-2.5 rounded-full border border-[#162A20] transition-colors cursor-pointer ${
                                                                    pIdx === safePage
                                                                        ? 'bg-[#C84B31]'
                                                                        : 'bg-[#FBF8F1] hover:bg-[#F4DE9B]'
                                                                }`}
                                                            />
                                                        )
                                                    )}
                                                </div>

                                                <span className="font-mono-tech text-[10px] font-extrabold text-[#162A20]">
                                                    {safePage + 1}/{totalPages}
                                                </span>

                                                <button
                                                    onClick={() =>
                                                        setPolaroidPage((p) =>
                                                            Math.min(
                                                                totalPages - 1,
                                                                p + 1
                                                            )
                                                        )
                                                    }
                                                    disabled={safePage >= totalPages - 1}
                                                    className="px-2.5 py-1 rounded-full bg-[#FBF8F1] border border-[#162A20] text-[10px] font-mono-tech font-extrabold text-[#162A20] hover:bg-[#F4DE9B] disabled:opacity-40 flex items-center gap-1 cursor-pointer disabled:cursor-not-allowed"
                                                >
                                                    <span>Next</span>
                                                    <ChevronRight size={12} />
                                                </button>
                                            </div>
                                        )}
                                    </div>
                                </>
                            ) : (
                                <div className="max-w-md mx-auto my-auto bg-[#FBF8F1] rounded-2xl border-2 border-dashed border-[#162A20] p-6 text-center space-y-3">
                                    <img
                                        src="/mascot/pika-nap.png"
                                        alt="Sleeping Pika"
                                        className="w-20 h-20 mx-auto object-contain"
                                    />
                                    <h3 className="font-editorial text-2xl sm:text-3xl text-[#162A20]">
                                        No Polaroids Pinned Yet
                                    </h3>
                                    <p className="text-xs text-[#5A655E] font-medium">
                                        You haven&apos;t photographed a{' '}
                                        <span className="font-extrabold text-[#162A20]">
                                            {speciesName}
                                        </span>{' '}
                                        yet. Spot one to ink this specimen and pin your first
                                        Polaroid here!
                                    </p>
                                    <div className="flex flex-col sm:flex-row gap-2 justify-center pt-1">
                                        <Link
                                            href="/"
                                            onClick={onClose}
                                            className="tactile-btn px-4 py-2 rounded-full bg-[#C84B31] text-[#FBF8F1] text-xs font-extrabold uppercase tracking-wider"
                                        >
                                            📷 Upload Sighting
                                        </Link>
                                        <button
                                            onClick={() => {
                                                setIsFlipped(false);
                                                setOpenDrawerTab('where');
                                            }}
                                            className="tactile-btn px-4 py-2 rounded-full bg-[#F4DE9B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider cursor-pointer"
                                        >
                                            📍 See Where to Spot
                                        </button>
                                    </div>
                                </div>
                            )}
                        </div>
                    </div>
                </div>
            </div>

            {/* ============================================================
                DETACHED COLLAPSIBLE FIELD GUIDE DRAWER (4 TABS INCL. SOCIAL)
               ============================================================ */}
            <div className="bg-[#FBF8F1] rounded-2xl border-2 border-[#162A20] tactile-shadow overflow-hidden">
                <div
                    className={`px-4 py-2.5 bg-[#F7F3E8] flex flex-wrap items-center justify-between gap-2 ${
                        openDrawerTab ? 'border-b-2 border-[#162A20]' : ''
                    }`}
                >
                    <div className="flex flex-wrap items-center gap-2 flex-1">
                        <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#5A655E] mr-1 hidden sm:inline">
                            Field Guide:
                        </span>
                        <button
                            onClick={() => toggleDrawerTab('map')}
                            className={`py-1.5 px-3.5 rounded-full font-extrabold text-xs uppercase tracking-wider flex items-center gap-1.5 border-2 border-[#162A20] transition-all cursor-pointer ${
                                openDrawerTab === 'map'
                                    ? 'bg-[#162A20] text-[#F4DE9B] tactile-shadow-sm'
                                    : 'bg-[#FBF8F1] text-[#162A20] hover:bg-[#F4DE9B]'
                            }`}
                        >
                            <Globe size={14} />
                            <span>Range Map</span>
                        </button>
                        <button
                            onClick={() => toggleDrawerTab('where')}
                            className={`py-1.5 px-3.5 rounded-full font-extrabold text-xs uppercase tracking-wider flex items-center gap-1.5 border-2 border-[#162A20] transition-all cursor-pointer ${
                                openDrawerTab === 'where'
                                    ? 'bg-[#C84B31] text-[#FBF8F1] tactile-shadow-sm'
                                    : 'bg-[#FBF8F1] text-[#162A20] hover:bg-[#F4DE9B]'
                            }`}
                        >
                            <MapPin size={14} />
                            <span>Where to See</span>
                        </button>
                        <button
                            onClick={() => toggleDrawerTab('taxonomy')}
                            className={`py-1.5 px-3.5 rounded-full font-extrabold text-xs uppercase tracking-wider flex items-center gap-1.5 border-2 border-[#162A20] transition-all cursor-pointer ${
                                openDrawerTab === 'taxonomy'
                                    ? 'bg-[#234733] text-[#F4DE9B] tactile-shadow-sm'
                                    : 'bg-[#FBF8F1] text-[#162A20] hover:bg-[#F4DE9B]'
                            }`}
                        >
                            <Dna size={14} />
                            <span>Species Info</span>
                        </button>
                        <button
                            onClick={() => toggleDrawerTab('social')}
                            className={`py-1.5 px-3.5 rounded-full font-extrabold text-xs uppercase tracking-wider flex items-center gap-1.5 border-2 border-[#162A20] transition-all cursor-pointer ${
                                openDrawerTab === 'social'
                                    ? 'bg-[#E8B84B] text-[#162A20] tactile-shadow-sm'
                                    : 'bg-[#FBF8F1] text-[#162A20] hover:bg-[#F4DE9B]'
                            }`}
                        >
                            <Users size={14} />
                            <span>Social</span>
                        </button>
                    </div>

                    <button
                        onClick={() =>
                            setOpenDrawerTab((prev) =>
                                prev ? null : initialTab || 'where'
                            )
                        }
                        className="px-2.5 py-1 rounded-full border border-[#162A20]/40 bg-[#FBF8F1] hover:bg-[#F4DE9B] text-[#162A20] font-mono-tech text-[10px] font-bold uppercase flex items-center gap-1 cursor-pointer"
                    >
                        <span>{openDrawerTab ? 'Hide' : 'Expand'}</span>
                        {openDrawerTab ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                    </button>
                </div>

                {openDrawerTab === 'map' && (
                    <div className="h-[380px] bg-[#FBF8F1]">
                        {speciesInfo.taxonomy?.taxon_id ? (
                            <SpeciesMap
                                taxonId={speciesInfo.taxonomy.taxon_id}
                                userLat={location?.lat}
                                userLng={location?.lng}
                                animalName={speciesName}
                                category={speciesInfo.category}
                                observations={observations}
                            />
                        ) : (
                            <div className="h-full flex items-center justify-center text-[#5A655E] font-mono-tech text-xs">
                                Range map unavailable — no iNaturalist taxon ID
                            </div>
                        )}
                    </div>
                )}

                {openDrawerTab === 'where' && (
                    <WhereToSee
                        taxonId={
                            latestEntry?.taxonId || speciesInfo?.taxonomy?.taxon_id
                        }
                        userLat={location?.lat}
                        userLng={location?.lng}
                        staticHotspots={speciesInfo.hotspots || []}
                    />
                )}

                {openDrawerTab === 'taxonomy' && (
                    <div className="p-5 sm:p-6 bg-[#FBF8F1] space-y-6">
                        {/* 1. Field Dossier (Naturalist Stats & Characteristics) */}
                        <div>
                            <h3 className="font-editorial text-2xl text-[#162A20] mb-3">
                                Field Profile &amp; Traits
                            </h3>
                            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                                {[
                                    ['Rarity', encounterTier],
                                    ['Habitat Zone', zoneLabel],
                                    ['Activity', activityWindow],
                                    ['Diet', speciesInfo.diet || 'Omnivore'],
                                    ['Size', speciesInfo.scale_label || 'Varies'],
                                    ['Weight', speciesInfo.weight_label || 'Varies'],
                                    ['Social', speciesInfo.social || 'Solitary'],
                                    ['Origin / IUCN', `${speciesInfo.category}${speciesInfo.iucn ? ` · ${speciesInfo.iucn}` : ''}`],
                                ].map(([label, val]) => (
                                    <div
                                        key={label}
                                        className="bg-[#F7F3E8] p-3 rounded-xl border-2 border-[#162A20] tactile-shadow-sm"
                                    >
                                        <p className="font-mono-tech text-[9px] text-[#5A655E] uppercase font-extrabold tracking-widest">
                                            {label}
                                        </p>
                                        <p className="text-sm font-extrabold text-[#162A20] mt-0.5 truncate" title={String(val)}>
                                            {val}
                                        </p>
                                    </div>
                                ))}
                            </div>
                        </div>

                        {/* 2. Linnaean Taxonomy */}
                        <div>
                            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                                <h3 className="font-editorial text-2xl text-[#162A20] flex items-center gap-2">
                                    <Dna size={20} className="text-[#C84B31]" />
                                    <span>Linnaean Scientific Classification</span>
                                </h3>
                                {speciesInfo.taxonomy?.taxon_id && (
                                    <a
                                        href={`https://www.inaturalist.org/taxa/${speciesInfo.taxonomy.taxon_id}`}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="tactile-btn px-3.5 py-1.5 rounded-full bg-[#F4DE9B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider inline-flex items-center gap-1.5"
                                    >
                                        <span>View on iNaturalist</span>
                                        <ExternalLink size={13} />
                                    </a>
                                )}
                            </div>

                            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3.5">
                                {(
                                    [
                                        ['Kingdom', speciesInfo.taxonomy?.kingdom],
                                        ['Phylum', speciesInfo.taxonomy?.phylum],
                                        ['Class', speciesInfo.taxonomy?.class],
                                        ['Order', speciesInfo.taxonomy?.order],
                                        ['Family', speciesInfo.taxonomy?.family],
                                        ['Genus', speciesInfo.taxonomy?.genus],
                                    ] as const
                                ).map(([rank, val]) =>
                                    val ? (
                                        <div
                                            key={rank}
                                            className="bg-[#F7F3E8] p-3.5 rounded-xl border-2 border-[#162A20] tactile-shadow-sm"
                                        >
                                            <p className="font-mono-tech text-[10px] text-[#5A655E] uppercase font-extrabold tracking-widest">
                                                {rank}
                                            </p>
                                            <p
                                                className={`text-base font-extrabold text-[#162A20] mt-1 ${
                                                    rank === 'Genus' ? 'italic' : ''
                                                }`}
                                            >
                                                {val}
                                            </p>
                                        </div>
                                    ) : null
                                )}
                            </div>
                        </div>
                    </div>
                )}

                {openDrawerTab === 'social' && (
                    <div className="p-6 bg-[#FBF8F1] flex flex-col sm:flex-row items-center gap-5">
                        <img
                            src="/mascot/pika-calling.png"
                            alt="Calling Pika"
                            className="w-20 h-20 object-contain shrink-0"
                        />
                        <div className="flex-1 text-center sm:text-left space-y-1.5">
                            <span className="px-2.5 py-0.5 rounded-full bg-[#F4DE9B] border border-[#162A20] font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#162A20]">
                                Ranger Field Log · Social Preview
                            </span>
                            <h3 className="font-editorial text-2xl text-[#162A20]">
                                Shared {speciesName} Sightings &amp; Park Activity
                            </h3>
                            <p className="text-xs sm:text-sm text-[#5A655E]">
                                Soon you&apos;ll see friend Polaroids spotted around your parks,
                                compare seasonal checklists together, and celebrate rare field
                                captures here.
                            </p>
                        </div>
                    </div>
                )}
            </div>

            {/* Interactive Two-Layer Polaroid Lightbox */}
            {selectedPolaroidIdx !== null && (
                <PolaroidLightbox
                    speciesInfo={speciesInfo}
                    entries={allSpeciesEntries}
                    initialIndex={selectedPolaroidIdx}
                    parks={parks}
                    onClose={() => setSelectedPolaroidIdx(null)}
                />
            )}
        </div>
    );
}
