'use client';

import { useState, useEffect, useMemo, Suspense } from 'react';
import { useSearchParams, useRouter } from 'next/navigation';
import { useApp, SpeciesInfo } from '@/lib/AppContext';
import AppHeader from '@/components/AppHeader';
import FieldFooter from '@/components/FieldFooter';
import SpotInkBackdrop from '@/components/SpotInkBackdrop';
import SpeciesCollectorCard from '@/components/SpeciesCollectorCard';
import { BiomeIcon, BiomeIconBadge, ClassIcon } from '@/components/FieldIcons';
import { Search, Compass, X, MapPin, ArrowUpDown, ChevronDown } from 'lucide-react';
import {
    speciesIconUrl,
    speciesThumbUrl,
    speciesSilhouetteUrl,
} from '@/lib/species';
import {
    ECOSYSTEM_LIST,
    EcosystemId,
    NORTH_AMERICA_REGIONS,
    ParkRecord,
    haversineKm,
    getSpeciesEcosystem,
    getSpeciesEcosystems,
    getEncounterTierBadgeClass,
    findStateCodeByNameOrCode,
    speciesMatchesPlace,
} from '@/lib/ecosystems';
import { computeSpeciesMastery, SpeciesMastery } from '@/lib/mastery';

type SortOption =
    | 'alpha_asc'
    | 'alpha_desc'
    | 'rarity_desc'
    | 'rarity_asc'
    | 'nearest'
    | 'mastered_first'
    | 'inked_first'
    | 'uninked_first'
    | 'size_desc'
    | 'size_asc'
    | 'photos_desc';

const TIER_RANK: Record<string, number> = {
    Abundant: 1,
    Familiar: 1,
    Sporadic: 2,
    Elusive: 3,
    Scarce: 4,
    Wonder: 5,
    Anomaly: 6,
};

const SORT_OPTIONS: Array<{ value: SortOption; label: string }> = [
    { value: 'alpha_asc', label: 'A–Z' },
    { value: 'alpha_desc', label: 'Z–A' },
    { value: 'rarity_desc', label: 'Rarity: Rarest First' },
    { value: 'rarity_asc', label: 'Rarity: Most Common' },
    { value: 'nearest', label: 'Nearest to Me' },
    { value: 'mastered_first', label: 'Mastered First' },
    { value: 'inked_first', label: 'Inked First' },
    { value: 'uninked_first', label: 'Un-inked First' },
    { value: 'size_desc', label: 'Size: Largest First' },
    { value: 'size_asc', label: 'Size: Smallest First' },
    { value: 'photos_desc', label: 'Most Polaroids' },
];

const CLASSES = [
    { id: 'All', label: 'All Classes' },
    { id: 'Mammalia', label: 'Mammals' },
    { id: 'Aves', label: 'Birds' },
    { id: 'Reptilia', label: 'Reptiles' },
    { id: 'Amphibia', label: 'Amphibians' },
    { id: 'Insecta', label: 'Insects' },
    { id: 'Arachnida', label: 'Arachnids' },
];

function AnidexContent() {
    const searchParams = useSearchParams();
    const router = useRouter();
    const { allSpecies, anidex, isUnlocked, location, setLocation } = useApp();

    const [filter, setFilter] = useState<'Total' | 'Native' | 'Invasive'>('Total');
    const [sortBy, setSortBy] = useState<SortOption>('alpha_asc');
    const [sortMenuOpen, setSortMenuOpen] = useState(false);
    const [localPresenceMap, setLocalPresenceMap] = useState<Record<string, number> | null>(
        null
    );
    const [selectedEcosystems, setSelectedEcosystems] = useState<EcosystemId[]>([]);
    const [selectedClasses, setSelectedClasses] = useState<string[]>([]);
    const [placeFilter, setPlaceFilter] = useState<{
        label: string;
        stateCode?: string;
        lat?: number;
        lng?: number;
    } | null>(null);
    const [parks, setParks] = useState<ParkRecord[]>([]);
    const [placeSpeciesMap, setPlaceSpeciesMap] = useState<Record<
        string,
        {
            spotability: string;
            count: number;
            rare_location?: boolean;
            rare_season?: boolean;
            peakMonths: string;
        }
    > | null>(null);
    const [placeLoading, setPlaceLoading] = useState(false);
    const [searchQuery, setSearchQuery] = useState('');

    // Collector Card Modal State
    const [expandedSpecies, setExpandedSpecies] = useState<{
        species: SpeciesInfo;
        plateNum: string;
        initialTab: 'map' | 'where' | 'taxonomy';
        initialFlipped?: boolean;
    } | null>(null);

    useEffect(() => {
        fetch('/parks.json')
            .then((r) => r.json())
            .then((data: ParkRecord[]) => setParks(data))
            .catch(() => {});
    }, []);

    useEffect(() => {
        const parkParam = searchParams.get('park');
        const stateParam = searchParams.get('state');
        const regionParam = searchParams.get('region');
        const ecoParam = searchParams.get('ecosystem') as EcosystemId | null;
        const latParam = searchParams.get('lat');
        const lngParam = searchParams.get('lng');
        const parsedLat = latParam ? Number(latParam) : undefined;
        const parsedLng = lngParam ? Number(lngParam) : undefined;
        const hasCoords =
            parsedLat !== undefined &&
            parsedLng !== undefined &&
            !Number.isNaN(parsedLat) &&
            !Number.isNaN(parsedLng);

        if (parkParam) {
            setPlaceFilter({
                label: parkParam,
                stateCode: stateParam || undefined,
                lat: hasCoords ? parsedLat : undefined,
                lng: hasCoords ? parsedLng : undefined,
            });
        } else if (regionParam) {
            const matchedState = findStateCodeByNameOrCode(stateParam || regionParam);
            setPlaceFilter({
                label: regionParam,
                stateCode: matchedState?.code || stateParam || undefined,
                lat: hasCoords ? parsedLat : matchedState?.lat,
                lng: hasCoords ? parsedLng : matchedState?.lng,
            });
        } else if (stateParam) {
            const matchedState = findStateCodeByNameOrCode(stateParam);
            setPlaceFilter({
                label: matchedState ? `${matchedState.name} (${matchedState.code})` : stateParam,
                stateCode: matchedState?.code || stateParam,
                lat: hasCoords ? parsedLat : matchedState?.lat,
                lng: hasCoords ? parsedLng : matchedState?.lng,
            });
        }

        if (ecoParam && ECOSYSTEM_LIST.some((e) => e.id === ecoParam)) {
            setSelectedEcosystems([ecoParam]);
        }
    }, [searchParams]);

    // Deep-link ?species=<name>&side=back opens the in-place Collector Card modal directly
    useEffect(() => {
        const speciesParam = searchParams.get('species');
        if (!speciesParam || !allSpecies.length) return;
        const sorted = [...allSpecies].sort((a, b) => a.name.localeCompare(b.name));
        const idx = sorted.findIndex(
            (s) => s.name.toLowerCase() === speciesParam.toLowerCase()
        );
        if (idx >= 0) {
            setExpandedSpecies({
                species: sorted[idx],
                plateNum: String(idx + 1).padStart(3, '0'),
                initialTab: 'map',
                initialFlipped: searchParams.get('side') === 'back',
            });
        }
    }, [searchParams, allSpecies]);

    // Resolve coordinates if URL specified a park/region without lat/lng
    useEffect(() => {
        if (!placeFilter || (placeFilter.lat !== undefined && placeFilter.lng !== undefined)) {
            return;
        }
        const labelLower = placeFilter.label.toLowerCase();
        const cleanLabel = labelLower.replace(/\b(national park|np|state park|sp)\b/g, '').trim();
        const matchedPark = parks.find(
            (p) =>
                p.name.toLowerCase() === labelLower ||
                (cleanLabel.length > 2 && p.name.toLowerCase().includes(cleanLabel))
        );
        if (matchedPark) {
            setPlaceFilter((prev) =>
                prev
                    ? {
                          ...prev,
                          lat: matchedPark.lat,
                          lng: matchedPark.lng,
                          stateCode: prev.stateCode || matchedPark.state,
                      }
                    : prev
            );
            return;
        }
        const regionMatch = NORTH_AMERICA_REGIONS.find(
            (r) =>
                r.code.toLowerCase() === (placeFilter.stateCode || '').toLowerCase() ||
                labelLower.includes(r.name.toLowerCase())
        );
        if (regionMatch) {
            setPlaceFilter((prev) =>
                prev ? { ...prev, lat: regionMatch.lat, lng: regionMatch.lng } : prev
            );
        }
    }, [placeFilter, parks]);

    // Fetch empirical GeoAtlas checklist whenever placeFilter has coordinates
    useEffect(() => {
        if (!placeFilter || placeFilter.lat === undefined || placeFilter.lng === undefined) {
            setPlaceSpeciesMap(null);
            setPlaceLoading(false);
            return;
        }
        let cancelled = false;
        setPlaceLoading(true);
        const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';
        fetch(
            `${API_BASE}/parks/checklist?lat=${placeFilter.lat}&lng=${placeFilter.lng}&month=0`
        )
            .then((r) => r.json())
            .then((data) => {
                if (cancelled) return;
                const map: Record<
                    string,
                    {
                        spotability: string;
                        count: number;
                        rare_location?: boolean;
                        rare_season?: boolean;
                        peakMonths: string;
                    }
                > = {};
                for (const item of data.species || []) {
                    map[item.name] = {
                        spotability: item.spotability,
                        count: item.count,
                        rare_location: Boolean(item.rare_location),
                        rare_season: Boolean(item.rare_season),
                        peakMonths: item.peakMonths,
                    };
                }
                setPlaceSpeciesMap(Object.keys(map).length > 0 ? map : null);
                setPlaceLoading(false);
            })
            .catch(() => {
                if (!cancelled) {
                    setPlaceSpeciesMap(null);
                    setPlaceLoading(false);
                }
            });
        return () => {
            cancelled = true;
        };
    }, [placeFilter?.lat, placeFilter?.lng, placeFilter?.label]);

    // Fetch local GeoAtlas presence whenever GPS location is available (for Local Horizon pill + Nearest sort)
    useEffect(() => {
        if (sortBy === 'nearest' && !location && typeof navigator !== 'undefined' && navigator.geolocation) {
            navigator.geolocation.getCurrentPosition(
                (pos) =>
                    setLocation({
                        lat: pos.coords.latitude,
                        lng: pos.coords.longitude,
                    }),
                () => {},
                { timeout: 8000 }
            );
            return;
        }
        if (!location) return;

        let cancelled = false;
        const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';
        fetch(
            `${API_BASE}/parks/checklist?lat=${location.lat}&lng=${location.lng}&month=0`
        )
            .then((r) => r.json())
            .then((data) => {
                if (cancelled) return;
                const counts: Record<string, number> = {};
                for (const item of data.species || []) {
                    counts[item.name] = item.count || 0;
                }
                setLocalPresenceMap(counts);
            })
            .catch(() => {
                if (!cancelled) setLocalPresenceMap(null);
            });
        return () => {
            cancelled = true;
        };
    }, [sortBy, location?.lat, location?.lng, setLocation]);

    const masteryBySpecies = useMemo(() => {
        const map: Record<string, SpeciesMastery> = {};
        const byName: Record<string, typeof anidex> = {};
        for (const entry of anidex) {
            if (!byName[entry.name]) byName[entry.name] = [];
            byName[entry.name].push(entry);
        }
        for (const [name, list] of Object.entries(byName)) {
            map[name] = computeSpeciesMastery(list, parks);
        }
        return map;
    }, [anidex, parks]);

    // Precompute nearest hotspot/park distance in km for each species when GPS is available
    const nearestDistMap = useMemo(() => {
        const distMap: Record<string, number> = {};
        if (!location || !allSpecies.length) return distMap;

        for (const sp of allSpecies) {
            let bestKm = Number.POSITIVE_INFINITY;
            for (const hs of sp.hotspots || []) {
                const parts = hs.split(',');
                const statePart =
                    parts.length > 1 ? parts[parts.length - 1].trim().toUpperCase() : '';
                const parkPart = parts[0]
                    .trim()
                    .toLowerCase()
                    .replace('national park', 'np')
                    .replace('state park', 'sp');

                const matchedPark = parks.find((p) => {
                    const pLower = p.name.toLowerCase();
                    if (pLower === parkPart || pLower === parts[0].trim().toLowerCase()) {
                        return true;
                    }
                    const base = parkPart.replace(/\b(np|sp)\b/g, '').trim();
                    return (
                        base.length > 3 &&
                        pLower.includes(base) &&
                        (!statePart || p.state === statePart)
                    );
                });

                if (matchedPark) {
                    const km = haversineKm(
                        location.lat,
                        location.lng,
                        matchedPark.lat,
                        matchedPark.lng
                    );
                    if (km < bestKm) bestKm = km;
                } else if (statePart) {
                    const reg = NORTH_AMERICA_REGIONS.find((r) => r.code === statePart);
                    if (reg) {
                        const km = haversineKm(location.lat, location.lng, reg.lat, reg.lng);
                        if (km < bestKm) bestKm = km;
                    }
                }
            }
            distMap[sp.name] = bestKm;
        }
        return distMap;
    }, [allSpecies, parks, location]);

    // Close modal on Escape key
    useEffect(() => {
        const onKeyDown = (e: KeyboardEvent) => {
            if (e.key === 'Escape') setExpandedSpecies(null);
        };
        window.addEventListener('keydown', onKeyDown);
        return () => window.removeEventListener('keydown', onKeyDown);
    }, []);

    const sortedAll = [...allSpecies].sort((a, b) => a.name.localeCompare(b.name));

    const getFilteredList = () => {
        let list = [...sortedAll];
        if (filter === 'Native') list = list.filter((s) => s.category === 'Native');
        if (filter === 'Invasive')
            list = list.filter((s) => s.category === 'Introduced');
        if (selectedClasses.length > 0) {
            list = list.filter((s) =>
                selectedClasses.includes(s.taxonomy?.class || '')
            );
        }
        if (selectedEcosystems.length > 0) {
            list = list.filter((s) =>
                getSpeciesEcosystems(s).some((e) => selectedEcosystems.includes(e.id))
            );
        }
        if (placeFilter) {
            if (placeSpeciesMap) {
                list = list
                    .filter((s) => Boolean(placeSpeciesMap[s.name]))
                    .sort(
                        (a, b) =>
                            (placeSpeciesMap[b.name]?.count || 0) -
                            (placeSpeciesMap[a.name]?.count || 0)
                    );
            } else if (!placeLoading) {
                list = list.filter((s) =>
                    speciesMatchesPlace(s, placeFilter.label, placeFilter.stateCode)
                );
            }
        }
        if (searchQuery.trim()) {
            const q = searchQuery.trim().toLowerCase();
            const stateMatch = findStateCodeByNameOrCode(q);
            list = list.filter((s) => {
                if (s.name.toLowerCase().includes(q)) return true;
                if ((s.scientific_name || '').toLowerCase().includes(q)) return true;
                if (speciesMatchesPlace(s, q, stateMatch?.code)) return true;
                return false;
            });
        }

        // Apply active sort (preserve placeSpeciesMap count order when placeFilter is active & sortBy is default alpha_asc)
        if (!(placeFilter && placeSpeciesMap && sortBy === 'alpha_asc')) {
            const photoCountFor = (name: string) =>
                anidex.filter((e) => e.name === name).length;

            list.sort((a, b) => {
                switch (sortBy) {
                    case 'alpha_desc':
                        return b.name.localeCompare(a.name);
                    case 'rarity_desc': {
                        const diff =
                            (TIER_RANK[b.encounter_tier || 'Abundant'] || 1) -
                            (TIER_RANK[a.encounter_tier || 'Abundant'] || 1);
                        return diff !== 0 ? diff : a.name.localeCompare(b.name);
                    }
                    case 'rarity_asc': {
                        const diff =
                            (TIER_RANK[a.encounter_tier || 'Abundant'] || 1) -
                            (TIER_RANK[b.encounter_tier || 'Abundant'] || 1);
                        return diff !== 0 ? diff : a.name.localeCompare(b.name);
                    }
                    case 'nearest': {
                        const localA = localPresenceMap?.[a.name] || 0;
                        const localB = localPresenceMap?.[b.name] || 0;
                        if (localA > 0 || localB > 0) {
                            if (localB !== localA) return localB - localA;
                        }
                        const dA = nearestDistMap[a.name] ?? Number.POSITIVE_INFINITY;
                        const dB = nearestDistMap[b.name] ?? Number.POSITIVE_INFINITY;
                        if (dA !== dB) return dA - dB;
                        return a.name.localeCompare(b.name);
                    }
                    case 'mastered_first': {
                        const mA = masteryBySpecies[a.name];
                        const mB = masteryBySpecies[b.name];
                        const mastDiff =
                            Number(Boolean(mB?.isMastered)) -
                            Number(Boolean(mA?.isMastered));
                        if (mastDiff !== 0) return mastDiff;
                        const eDiff = (mB?.earnedCount || 0) - (mA?.earnedCount || 0);
                        if (eDiff !== 0) return eDiff;
                        const uDiff =
                            Number(isUnlocked(b.name)) - Number(isUnlocked(a.name));
                        return uDiff !== 0 ? uDiff : a.name.localeCompare(b.name);
                    }
                    case 'inked_first': {
                        const uDiff =
                            Number(isUnlocked(b.name)) - Number(isUnlocked(a.name));
                        if (uDiff !== 0) return uDiff;
                        const pDiff = photoCountFor(b.name) - photoCountFor(a.name);
                        return pDiff !== 0 ? pDiff : a.name.localeCompare(b.name);
                    }
                    case 'uninked_first': {
                        const uDiff =
                            Number(isUnlocked(a.name)) - Number(isUnlocked(b.name));
                        return uDiff !== 0 ? uDiff : a.name.localeCompare(b.name);
                    }
                    case 'size_desc': {
                        const sDiff = (b.scale_ft || 0) - (a.scale_ft || 0);
                        return sDiff !== 0 ? sDiff : a.name.localeCompare(b.name);
                    }
                    case 'size_asc': {
                        const sDiff = (a.scale_ft || 0) - (b.scale_ft || 0);
                        return sDiff !== 0 ? sDiff : a.name.localeCompare(b.name);
                    }
                    case 'photos_desc': {
                        const pDiff = photoCountFor(b.name) - photoCountFor(a.name);
                        return pDiff !== 0 ? pDiff : a.name.localeCompare(b.name);
                    }
                    case 'alpha_asc':
                    default:
                        return a.name.localeCompare(b.name);
                }
            });
        }

        return list;
    };

    const filteredList = getFilteredList();
    const observedCount = filteredList.filter((s) => isUnlocked(s.name)).length;
    const totalUnlockedAll = sortedAll.filter((s) => isUnlocked(s.name)).length;
    const totalMasteredAll = sortedAll.filter((s) => masteryBySpecies[s.name]?.isMastered).length;
    const localSpeciesNames = localPresenceMap
        ? Object.keys(localPresenceMap).filter((n) =>
              sortedAll.some((s) => s.name === n)
          )
        : [];
    const localUnlockedCount = localSpeciesNames.filter((n) => isUnlocked(n)).length;
    const isNearYouFiltered = placeFilter?.label === 'Near You';

    const parkSuggestions =
        searchQuery.trim().length >= 3 && !placeFilter
            ? parks
                  .filter((p) =>
                      p.name.toLowerCase().includes(searchQuery.trim().toLowerCase())
                  )
                  .slice(0, 3)
            : [];

    return (
        <main className="min-h-screen bg-[#EAE3D2] text-[#162A20] pb-28">
            <AppHeader
                observedCount={observedCount}
                totalCount={filteredList.length}
                filter={filter}
            />

            <div className="max-w-6xl mx-auto px-4 pt-5">
                {/* ============================================================
                    TOP MASTHEAD & BARCODE PROGRESS STRIP (B1 COLLECTOR DECK)
                   ============================================================ */}
                <div className="bg-[#FBF8F1] rounded-2xl border-2 border-[#162A20] tactile-shadow p-4 sm:p-5 mb-6 space-y-4">
                    <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
                        <div>
                            <div className="flex flex-wrap items-center gap-2">
                                <span className="px-2.5 py-0.5 rounded-full bg-[#162A20] text-[#F4DE9B] font-mono-tech text-[10px] font-extrabold uppercase tracking-widest">
                                    ISSUE 01 · LIFELIST {totalUnlockedAll} INKED
                                </span>
                                {totalMasteredAll > 0 && (
                                    <span className="px-2.5 py-0.5 rounded-full bg-[#E8B84B] text-[#162A20] border border-[#162A20] font-mono-tech text-[10px] font-extrabold uppercase tracking-wider">
                                        ★ {totalMasteredAll} MASTERED
                                    </span>
                                )}
                                {localSpeciesNames.length > 0 && location && (
                                    <button
                                        type="button"
                                        onClick={() => {
                                            if (isNearYouFiltered) {
                                                setPlaceFilter(null);
                                                router.replace('/anidex');
                                            } else {
                                                setPlaceFilter({
                                                    label: 'Near You',
                                                    lat: location.lat,
                                                    lng: location.lng,
                                                });
                                            }
                                        }}
                                        className={`px-2.5 py-0.5 rounded-full border font-mono-tech text-[10px] font-extrabold uppercase tracking-wider cursor-pointer transition-colors ${
                                            isNearYouFiltered
                                                ? 'bg-[#234733] text-[#F4DE9B] border-[#162A20]'
                                                : 'bg-[#F7F3E8] hover:bg-[#F4DE9B] text-[#234733] border-[#162A20]/50'
                                        }`}
                                    >
                                        Near You: {localUnlockedCount}/{localSpeciesNames.length}
                                    </button>
                                )}
                                <span className="font-mono-tech text-[11px] font-extrabold text-[#C84B31]">
                                    Showing {observedCount}/{filteredList.length} plates
                                </span>
                            </div>
                            <h2 className="font-editorial text-3xl sm:text-4xl text-[#162A20] leading-none mt-1.5">
                                AniDex Collector Press
                            </h2>
                        </div>

                        {/* Search Input (Species, Park, State, County, City) + Total/Native/Invasive */}
                        <div className="flex flex-wrap items-center gap-2.5">
                            <div className="relative flex-1 sm:w-72 min-w-[220px]">
                                <Search
                                    size={15}
                                    className="absolute left-3.5 top-1/2 -translate-y-1/2 text-[#5A655E]"
                                />
                                <input
                                    type="text"
                                    placeholder="Search species, park, state, city..."
                                    value={searchQuery}
                                    onChange={(e) => setSearchQuery(e.target.value)}
                                    className="w-full pl-9 pr-8 py-2 bg-[#F7F3E8] border-2 border-[#162A20] rounded-full text-xs font-bold text-[#162A20] placeholder:text-[#5A655E] focus:outline-none focus:bg-white"
                                />
                                {searchQuery && (
                                    <button
                                        onClick={() => setSearchQuery('')}
                                        className="absolute right-3 top-1/2 -translate-y-1/2 text-[#5A655E] hover:text-[#162A20] cursor-pointer"
                                    >
                                        <X size={14} />
                                    </button>
                                )}
                            </div>

                            <div className="flex bg-[#EAE3D2] rounded-full p-1 border-2 border-[#162A20]">
                                {(['Total', 'Native', 'Invasive'] as const).map((f) => (
                                    <button
                                        key={f}
                                        onClick={() => setFilter(f)}
                                        className={`px-3 py-1 rounded-full text-[11px] font-mono-tech font-extrabold uppercase tracking-wider transition-all cursor-pointer ${
                                            filter === f
                                                ? f === 'Invasive'
                                                    ? 'bg-[#C84B31] text-[#FBF8F1]'
                                                    : 'bg-[#162A20] text-[#F4DE9B]'
                                                : 'text-[#162A20] hover:bg-[#F4DE9B]/50'
                                        }`}
                                    >
                                        {f}
                                    </button>
                                ))}
                            </div>
                        </div>
                    </div>

                    {/* Instant Park Filter Suggestions when typing a park name */}
                    {parkSuggestions.length > 0 && (
                        <div className="flex flex-wrap items-center gap-2 pt-1">
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E]">
                                Filter by Park Fauna:
                            </span>
                            {parkSuggestions.map((p) => (
                                <button
                                    key={p.id}
                                    onClick={() => {
                                        setPlaceFilter({
                                            label: p.name,
                                            stateCode: p.state,
                                            lat: p.lat,
                                            lng: p.lng,
                                        });
                                        setSearchQuery('');
                                    }}
                                    className="px-3 py-1 rounded-full bg-[#F4DE9B] hover:bg-[#E8B84B] border-2 border-[#162A20] text-xs font-extrabold text-[#162A20] tactile-shadow-sm flex items-center gap-1.5 cursor-pointer"
                                >
                                    <span>🏞️ {p.name} ({p.state}) →</span>
                                </button>
                            ))}
                        </div>
                    )}

                    {/* 100-Species Barcode Tick Matrix */}
                    {sortedAll.length > 0 && (
                        <div className="pt-1">
                            <div className="flex items-center justify-between text-[10px] font-mono-tech font-bold text-[#5A655E] mb-1">
                                <span>COLLECTION PRESS MATRIX</span>
                                <span>
                                    {Math.round(
                                        (totalUnlockedAll / Math.max(1, sortedAll.length)) * 100
                                    )}
                                    % COMPLETE ({totalUnlockedAll}/{sortedAll.length})
                                </span>
                            </div>
                            <div className="grid grid-flow-col auto-cols-fr gap-[2px] h-3 bg-[#EAE3D2] p-0.5 rounded-md border border-[#162A20]">
                                {sortedAll.map((s) => {
                                    const unl = isUnlocked(s.name);
                                    return (
                                        <div
                                            key={s.name}
                                            title={`${s.name} (${unl ? 'Inked' : 'Un-inked'})`}
                                            className={`h-full rounded-[1px] ${
                                                unl ? 'bg-[#C84B31]' : 'bg-[#162A20]/15'
                                            }`}
                                        />
                                    );
                                })}
                            </div>
                        </div>
                    )}

                    {/* Ecosystem Filter Row + Class Filter Row + Active Place Chip */}
                    <div className="pt-2 border-t border-[#162A20]/15 flex flex-col gap-2.5">
                        <div className="flex items-center gap-1.5 overflow-x-auto pb-1 no-scrollbar">
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E] mr-1 shrink-0">
                                Biome:
                            </span>
                            <button
                                onClick={() => setSelectedEcosystems([])}
                                className={`px-3 py-1 rounded-full text-xs font-extrabold border-2 border-[#162A20] shrink-0 transition-all cursor-pointer flex items-center gap-1.5 ${
                                    selectedEcosystems.length === 0
                                        ? 'bg-[#162A20] text-[#F4DE9B] tactile-shadow-sm'
                                        : 'bg-[#F7F3E8] text-[#162A20] hover:bg-[#F4DE9B]'
                                }`}
                            >
                                <BiomeIcon id="all" size={14} />
                                <span>All Biomes</span>
                            </button>
                            {ECOSYSTEM_LIST.map((eco) => {
                                const active = selectedEcosystems.includes(eco.id);
                                return (
                                    <button
                                        key={eco.id}
                                        onClick={() =>
                                            setSelectedEcosystems((prev) =>
                                                prev.includes(eco.id)
                                                    ? prev.filter((id) => id !== eco.id)
                                                    : [...prev, eco.id]
                                            )
                                        }
                                        className={`px-3 py-1 rounded-full text-xs font-extrabold border-2 border-[#162A20] shrink-0 transition-all cursor-pointer flex items-center gap-1.5 ${
                                            active
                                                ? 'bg-[#C84B31] text-[#FBF8F1] tactile-shadow-sm'
                                                : 'bg-[#F7F3E8] text-[#162A20] hover:bg-[#F4DE9B]'
                                        }`}
                                    >
                                        <BiomeIcon id={eco.id} size={14} />
                                        <span>{eco.shortName}</span>
                                    </button>
                                );
                            })}
                        </div>

                        <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-1.5 overflow-x-auto pb-1 no-scrollbar min-w-0">
                                <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E] mr-1 shrink-0">
                                    Class:
                                </span>
                                {CLASSES.map((cls) => {
                                    const isAll = cls.id === 'All';
                                    const active = isAll
                                        ? selectedClasses.length === 0
                                        : selectedClasses.includes(cls.id);
                                    return (
                                        <button
                                            key={cls.id}
                                            onClick={() => {
                                                if (isAll) {
                                                    setSelectedClasses([]);
                                                } else {
                                                    setSelectedClasses((prev) =>
                                                        prev.includes(cls.id)
                                                            ? prev.filter((id) => id !== cls.id)
                                                            : [...prev, cls.id]
                                                    );
                                                }
                                            }}
                                            className={`px-2.5 py-1 rounded-full text-[11px] font-bold border border-[#162A20] shrink-0 transition-all cursor-pointer flex items-center gap-1.5 ${
                                                active
                                                    ? 'bg-[#F4DE9B] text-[#162A20] font-extrabold tactile-shadow-sm'
                                                    : 'bg-[#FBF8F1] text-[#5A655E] hover:text-[#162A20]'
                                            }`}
                                        >
                                            <ClassIcon taxonClass={cls.id} size={13} />
                                            <span>{cls.label}</span>
                                        </button>
                                    );
                                })}
                            </div>

                            <div className="ml-auto flex flex-wrap items-center gap-2 shrink-0">
                                {placeFilter && (
                                    <button
                                        onClick={() => {
                                            setPlaceFilter(null);
                                            router.replace('/anidex');
                                        }}
                                        className="px-3 py-1 rounded-full bg-[#234733] text-[#F4DE9B] border-2 border-[#162A20] text-xs font-extrabold flex items-center gap-1.5 shrink-0 cursor-pointer"
                                    >
                                        <MapPin size={12} />
                                        <span>Region: {placeFilter.label}</span>
                                        <X size={12} />
                                    </button>
                                )}

                                <div className="relative">
                                    <button
                                        type="button"
                                        onClick={() => setSortMenuOpen((o) => !o)}
                                        aria-label="Sort AniDex species"
                                        aria-expanded={sortMenuOpen}
                                        className="inline-flex items-center gap-1.5 h-8 px-3 rounded-full bg-[#F7F3E8] hover:bg-[#F4DE9B]/60 border-2 border-[#162A20] tactile-shadow-sm text-[11px] font-mono-tech font-extrabold text-[#162A20] cursor-pointer transition-colors"
                                    >
                                        <ArrowUpDown size={12} className="text-[#C84B31] shrink-0" />
                                        <span className="uppercase tracking-wider text-[#5A655E]">
                                            Sort:
                                        </span>
                                        <span className="font-extrabold text-[#162A20]">
                                            {SORT_OPTIONS.find((o) => o.value === sortBy)?.label ||
                                                'A–Z'}
                                        </span>
                                        <ChevronDown
                                            size={12}
                                            className={`text-[#162A20] shrink-0 transition-transform ${
                                                sortMenuOpen ? 'rotate-180' : ''
                                            }`}
                                        />
                                    </button>

                                    {sortMenuOpen && (
                                        <>
                                            <div
                                                className="fixed inset-0 z-40"
                                                onClick={() => setSortMenuOpen(false)}
                                            />
                                            <div className="absolute right-0 mt-1.5 w-52 bg-[#FBF8F1] border-2 border-[#162A20] rounded-2xl tactile-shadow-lg py-1.5 z-50 overflow-hidden">
                                                {SORT_OPTIONS.map((opt) => {
                                                    const active = sortBy === opt.value;
                                                    return (
                                                        <button
                                                            key={opt.value}
                                                            type="button"
                                                            onClick={() => {
                                                                setSortBy(opt.value);
                                                                setSortMenuOpen(false);
                                                            }}
                                                            className={`w-full px-3.5 py-2 text-left font-mono-tech text-[11px] font-extrabold flex items-center justify-between cursor-pointer transition-colors ${
                                                                active
                                                                    ? 'bg-[#162A20] text-[#F4DE9B]'
                                                                    : 'text-[#162A20] hover:bg-[#F4DE9B]/50'
                                                            }`}
                                                        >
                                                            <span>{opt.label}</span>
                                                            {active && <span>✓</span>}
                                                        </button>
                                                    );
                                                })}
                                            </div>
                                        </>
                                    )}
                                </div>
                                {sortBy === 'nearest' && !location && (
                                    <span className="font-mono-tech text-[10px] font-bold text-[#C84B31]">
                                        Enable GPS for nearest park order
                                    </span>
                                )}
                            </div>
                        </div>
                    </div>
                </div>

                {/* ============================================================
                    UNIFORM COLLECTOR DECK GRID (CLICK -> EXPAND & 3D FLIP)
                   ============================================================ */}
                <div className="grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 gap-x-4 gap-y-7 pt-3">
                    {filteredList.map((species) => {
                        const unlocked = isUnlocked(species.name);
                        const entries = anidex.filter((e) => e.name === species.name);
                        const photoCount = entries.length;
                        const plateNum = String(
                            sortedAll.findIndex((s) => s.name === species.name) + 1
                        ).padStart(3, '0');
                        const eco = getSpeciesEcosystem(species);
                        const ecosystems = getSpeciesEcosystems(species);
                        const placeSpot = placeFilter ? placeSpeciesMap?.[species.name] : undefined;
                        const primaryHotspot =
                            species.hotspots && species.hotspots.length > 0
                                ? species.hotspots[0]
                                      .replace('National Park', 'NP')
                                      .replace('State Park', 'SP')
                                : `${eco.name} Habitat`;

                        if (unlocked) {
                            const mastery = masteryBySpecies[species.name];
                            const isMastered = Boolean(mastery?.isMastered);
                            return (
                                <div
                                    key={species.name}
                                    onClick={() =>
                                        setExpandedSpecies({
                                            species,
                                            plateNum,
                                            initialTab: 'map',
                                        })
                                    }
                                    role="button"
                                    tabIndex={0}
                                    onKeyDown={(e) => {
                                        if (e.key === 'Enter' || e.key === ' ') {
                                            e.preventDefault();
                                            setExpandedSpecies({
                                                species,
                                                plateNum,
                                                initialTab: 'map',
                                            });
                                        }
                                    }}
                                    className={`group relative bg-[#FBF8F1] rounded-2xl border-2 border-[#162A20] tactile-shadow hover:-translate-y-1 transition-all flex flex-col pt-2 overflow-visible cursor-pointer text-left ${
                                        isMastered ? 'plate-mastered-gold' : ''
                                    }`}
                                >
                                    <div className="px-3 pb-1.5 flex items-center justify-between text-[10px] font-mono-tech font-extrabold">
                                        <span
                                            className={`px-2 py-0.5 rounded-full border text-[9px] uppercase tracking-wider ${getEncounterTierBadgeClass(
                                                species.encounter_tier
                                            )}`}
                                        >
                                            {species.encounter_tier || 'Abundant'}
                                        </span>
                                        <div className="flex items-center gap-1">
                                            {placeSpot && (
                                                <span
                                                    className={`px-1.5 py-0.5 rounded text-[8px] uppercase ${
                                                        placeSpot.rare_location
                                                            ? 'bg-[#C84B31] text-[#FBF8F1]'
                                                            : 'bg-[#234733] text-[#F4DE9B]'
                                                    }`}
                                                >
                                                    {placeSpot.rare_location
                                                        ? `${placeSpot.count} · Rare`
                                                        : `${placeSpot.count} logged`}
                                                </span>
                                            )}
                                            {species.category === 'Introduced' && (
                                                <span className="px-1.5 py-0.5 rounded bg-[#C84B31] text-[#FBF8F1] text-[8px] uppercase">
                                                    INVASIVE
                                                </span>
                                            )}
                                            <span
                                                className={`px-1.5 py-0.5 rounded border text-[9px] uppercase tracking-wider ${
                                                    isMastered
                                                        ? 'bg-[#E8B84B] border-[#162A20] text-[#162A20]'
                                                        : 'bg-[#C84B31] border-[#162A20]/50 text-[#FBF8F1]'
                                                }`}
                                            >
                                                {isMastered ? `★ ${photoCount} INKED` : `${photoCount} INKED`}
                                            </span>
                                        </div>
                                    </div>

                                    <div className="relative mx-2.5 h-32 rounded-xl border-2 border-[#162A20] overflow-hidden">
                                        <SpotInkBackdrop
                                            ecosystemId={eco.id}
                                            className="w-full h-full object-cover"
                                        />

                                        <div className="absolute inset-0 py-1.5 px-3 flex items-center justify-center pointer-events-none z-10">
                                            <div className="w-[85%] h-[85%] flex items-center justify-center">
                                                <img
                                                    src={speciesThumbUrl(species.name)}
                                                    alt={species.name}
                                                    loading="lazy"
                                                    decoding="async"
                                                    className="w-full h-full object-contain cutout-animal-art group-hover:scale-105 transition-transform duration-300"
                                                    onError={(e) => {
                                                        const img = e.target as HTMLImageElement;
                                                        if (!img.src.includes('/icons/web/')) {
                                                            img.src = speciesIconUrl(species.name);
                                                        } else if (!img.src.endsWith('/icons/default.png')) {
                                                            img.src = '/icons/default.png';
                                                        }
                                                    }}
                                                />
                                            </div>
                                        </div>
                                    </div>

                                    <div className="p-3 pt-2.5 flex-1 flex flex-col justify-between">
                                        <div>
                                            <h3 className="font-extrabold text-sm text-[#162A20] leading-tight line-clamp-1 group-hover:text-[#C84B31] transition-colors">
                                                {species.name}
                                            </h3>
                                            {species.scientific_name && (
                                                <p className="text-[10px] font-mono-tech italic text-[#5A655E] truncate mt-0.5">
                                                    {species.scientific_name}
                                                </p>
                                            )}
                                        </div>

                                        <div className="mt-2 pt-2 border-t border-[#162A20]/15 flex items-center justify-between gap-2 text-[10px] font-mono-tech font-bold">
                                            <div className="flex items-center gap-1 min-w-0">
                                                {ecosystems.map((eMeta) => (
                                                    <BiomeIconBadge
                                                        key={eMeta.id}
                                                        ecosystem={eMeta}
                                                        size="xs"
                                                    />
                                                ))}
                                            </div>
                                            <span className="text-[#C84B31] group-hover:translate-x-0.5 transition-transform shrink-0">
                                                Expand / Flip →
                                            </span>
                                        </div>
                                    </div>
                                </div>
                            );
                        }

                        /* C1 WOODCUT GHOST PLATE (LOCKED) */
                        return (
                            <div
                                key={species.name}
                                onClick={() =>
                                    setExpandedSpecies({
                                        species,
                                        plateNum,
                                        initialTab: 'where',
                                    })
                                }
                                role="button"
                                tabIndex={0}
                                onKeyDown={(e) => {
                                    if (e.key === 'Enter' || e.key === ' ') {
                                        e.preventDefault();
                                        setExpandedSpecies({
                                            species,
                                            plateNum,
                                            initialTab: 'where',
                                        });
                                    }
                                }}
                                className="group relative parchment-dots rounded-2xl border-2 border-dashed border-[#162A20]/70 hover:border-[#162A20] hover:bg-[#F7F3E8] hover:-translate-y-1 transition-all flex flex-col pt-2 overflow-hidden cursor-pointer text-left"
                            >
                                <div className="px-3 pb-1.5 flex items-center justify-between text-[10px] font-mono-tech font-bold text-[#5A655E]">
                                    <span
                                        className={`px-2 py-0.5 rounded-full border text-[9px] font-extrabold uppercase tracking-wider ${getEncounterTierBadgeClass(
                                            species.encounter_tier
                                        )}`}
                                    >
                                        {species.encounter_tier || 'Abundant'}
                                    </span>
                                    <div className="flex items-center gap-1">
                                        {placeSpot && (
                                            <span
                                                className={`px-1.5 py-0.5 rounded text-[8px] font-extrabold uppercase ${
                                                    placeSpot.rare_location
                                                        ? 'bg-[#C84B31] text-[#FBF8F1]'
                                                        : 'bg-[#234733] text-[#F4DE9B]'
                                                }`}
                                            >
                                                {placeSpot.rare_location
                                                    ? `${placeSpot.count} · Rare`
                                                    : `${placeSpot.count} logged`}
                                            </span>
                                        )}
                                        <span className="px-1.5 py-0.5 rounded bg-[#EAE3D2] border border-[#162A20]/40 text-[9px] uppercase tracking-wider text-[#162A20]">
                                            UN-INKED
                                        </span>
                                    </div>
                                </div>

                                <div className="relative mx-2.5 h-32 rounded-xl border border-dashed border-[#162A20]/40 bg-[#EAE3D2]/60 flex items-center justify-center py-1.5 px-3 overflow-hidden">
                                    <div className="w-[85%] h-[85%] flex items-center justify-center">
                                        <img
                                            src={speciesSilhouetteUrl(species.name)}
                                            alt={species.name}
                                            loading="lazy"
                                            decoding="async"
                                            className="w-full h-full object-contain group-hover:scale-105 transition-transform"
                                            onError={(e) => {
                                                const img = e.target as HTMLImageElement;
                                                if (!img.src.includes('/icons/web/')) {
                                                    img.src = speciesIconUrl(species.name);
                                                    img.classList.add('woodcut-ghost-art');
                                                } else if (!img.src.endsWith('/icons/default.png')) {
                                                    img.src = '/icons/default.png';
                                                }
                                            }}
                                        />
                                    </div>
                                    <div className="absolute bottom-1.5 right-1.5 flex items-center gap-1">
                                        {ecosystems.map((eMeta) => (
                                            <BiomeIconBadge
                                                key={eMeta.id}
                                                ecosystem={eMeta}
                                                size="xs"
                                            />
                                        ))}
                                    </div>
                                </div>

                                <div className="p-3 pt-2.5 flex-1 flex flex-col justify-between">
                                    <div>
                                        <h3 className="font-extrabold text-sm text-[#162A20]/85 leading-tight line-clamp-1">
                                            {species.name}
                                        </h3>
                                        {species.scientific_name && (
                                            <p className="text-[10px] font-mono-tech italic text-[#5A655E] truncate mt-0.5">
                                                {species.scientific_name}
                                            </p>
                                        )}
                                    </div>

                                    <div className="mt-2 px-2 py-1 rounded-lg bg-[#F4DE9B]/80 border border-[#162A20] text-[9px] font-mono-tech font-extrabold text-[#162A20] flex items-center gap-1 truncate group-hover:bg-[#E8B84B]">
                                        <Compass size={11} className="text-[#C84B31] shrink-0" />
                                        <span className="truncate">Spot: {primaryHotspot}</span>
                                    </div>
                                </div>
                            </div>
                        );
                    })}
                </div>

                {filteredList.length === 0 && (
                    <div className="text-center py-14 bg-[#FBF8F1] rounded-2xl border-2 border-dashed border-[#162A20]/40 mt-4">
                        <img
                            src="/mascot/pika-nap.png"
                            alt="Sleeping Pika"
                            className="w-24 h-24 mx-auto mb-2 object-contain"
                        />
                        <p className="font-editorial text-2xl text-[#162A20]">
                            No Collector Plates Match This Filter
                        </p>
                        <button
                            onClick={() => {
                                setFilter('Total');
                                setSelectedEcosystems([]);
                                setSelectedClasses([]);
                                setPlaceFilter(null);
                                setSearchQuery('');
                                router.replace('/anidex');
                            }}
                            className="mt-4 tactile-btn px-4 py-2 rounded-full bg-[#F4DE9B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider cursor-pointer"
                        >
                            Reset All Filters
                        </button>
                    </div>
                )}
            </div>

            {/* ============================================================
                IN-PLACE EXPANDING & 3D-FLIPPING COLLECTOR CARD MODAL
               ============================================================ */}
            {expandedSpecies && (
                <div
                    className="fixed inset-0 z-[1500] bg-[#162A20]/75 backdrop-blur-xs overflow-y-auto p-3 sm:p-6 flex items-start justify-center"
                    onClick={() => setExpandedSpecies(null)}
                >
                    <div
                        className="w-full max-w-5xl my-auto py-4 animate-card-expand"
                        onClick={(e) => e.stopPropagation()}
                    >
                        <SpeciesCollectorCard
                            speciesInfo={expandedSpecies.species}
                            plateNum={expandedSpecies.plateNum}
                            initialTab={expandedSpecies.initialTab}
                            initialFlipped={Boolean(expandedSpecies.initialFlipped)}
                            onClose={() => setExpandedSpecies(null)}
                            isModal={true}
                        />
                    </div>
                </div>
            )}

            <FieldFooter />
        </main>
    );
}

export default function AnidexPage() {
    return (
        <Suspense
            fallback={
                <div className="min-h-screen bg-[#EAE3D2] flex items-center justify-center font-mono-tech text-xs font-bold uppercase">
                    Loading Collector Deck...
                </div>
            }
        >
            <AnidexContent />
        </Suspense>
    );
}
