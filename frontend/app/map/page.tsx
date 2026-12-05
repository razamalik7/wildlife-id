'use client';

import { useState, useEffect, useMemo, Suspense } from 'react';
import { useSearchParams } from 'next/navigation';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import {
    Loader2,
    Filter,
    Search,
    Layers,
    BookOpen,
    X,
    ExternalLink,
    Compass,
    Users,
    Camera,
} from 'lucide-react';
import AppHeader from '@/components/AppHeader';
import { BiomeIcon, ClassIcon } from '@/components/FieldIcons';
import { supabase } from '@/lib/supabase';
import { useApp } from '@/lib/AppContext';
import {
    speciesThumbUrl,
    speciesSilhouetteUrl,
} from '@/lib/species';
import {
    ECOSYSTEM_LIST,
    NORTH_AMERICA_REGIONS,
    PARK_CATEGORIES,
    ParkRecord,
    PlaceSearchResult,
    haversineKm,
    findNearestPark,
    findStateCodeByNameOrCode,
    speciesMatchesPlace,
} from '@/lib/ecosystems';

const ObservationsMap = dynamic(() => import('@/components/ObservationsMap'), {
    ssr: false,
    loading: () => (
        <div className="w-full h-full flex items-center justify-center bg-[#EAE3D2]">
            <div className="text-center bg-[#FBF8F1] px-6 py-5 rounded-2xl border-2 border-[#162A20] tactile-shadow">
                <Loader2 className="w-7 h-7 animate-spin text-[#C84B31] mx-auto mb-2" />
                <p className="text-[#162A20] text-xs font-mono-tech font-extrabold tracking-widest uppercase">
                    UNFOLDING FIELD ATLAS...
                </p>
            </div>
        </div>
    ),
});

const CLASSES = [
    'All',
    'Mammalia',
    'Aves',
    'Reptilia',
    'Amphibia',
    'Insecta',
    'Arachnida',
];
const STATUSES = ['All', 'Native', 'Introduced', 'Domestic'];

function MapPageContent() {
    const searchParams = useSearchParams();
    const { user, isDemoUser, anidex, allSpecies, isUnlocked } = useApp();

    const [observations, setObservations] = useState<any[]>([]);
    const [parks, setParks] = useState<ParkRecord[]>([]);
    const [loading, setLoading] = useState(true);

    // Map Overlays & Filters
    const [showEcosystems, setShowEcosystems] = useState(false);
    const [filterClass, setFilterClass] = useState('All');
    const [filterStatus, setFilterStatus] = useState('All');
    const [isFilterOpen, setIsFilterOpen] = useState(false);

    // Unified Search (Parks + States + Counties + Cities)
    const [placeQuery, setPlaceQuery] = useState('');
    const [nominatimResults, setNominatimResults] = useState<PlaceSearchResult[]>([]);
    const [searchingGeo, setSearchingGeo] = useState(false);
    const [selectedPlace, setSelectedPlace] = useState<PlaceSearchResult | null>(null);
    const [checklist, setChecklist] = useState<
        Array<{
            name: string;
            scientific_name: string;
            category: string;
            class: string;
            count: number;
            spotability: string;
            rare_location?: boolean;
            rare_season?: boolean;
            peakMonths: string;
        }>
    >([]);
    const [checklistLoading, setChecklistLoading] = useState(false);
    const [checklistFilter, setChecklistFilter] = useState<'all' | 'uninked' | 'inked'>('all');
    const [placePanelTab, setPlacePanelTab] = useState<'checklist' | 'guestbook'>('checklist');
    const [communityPlaceObs, setCommunityPlaceObs] = useState<
        Array<{
            id: string;
            species: string;
            image_url?: string;
            observed_at: string;
            username: string;
            avatar_pika: string;
            note?: string;
        }>
    >([]);
    const [flyTarget, setFlyTarget] = useState<{
        lat: number;
        lng: number;
        zoom?: number;
        bounds?: [[number, number], [number, number]];
    } | null>(null);

    // Load 8,719 Parks from /parks.json
    useEffect(() => {
        fetch('/parks.json')
            .then((r) => r.json())
            .then((data: ParkRecord[]) => {
                setParks(data);
                const parkParam = searchParams.get('park');
                if (parkParam) {
                    const found = data.find(
                        (p) =>
                            p.name.toLowerCase() === parkParam.toLowerCase() ||
                            p.name
                                .toLowerCase()
                                .includes(
                                    parkParam
                                        .replace('National Park', 'NP')
                                        .toLowerCase()
                                )
                    );
                    if (found) {
                        const place: PlaceSearchResult = {
                            id: `park-${found.id}`,
                            kind: 'park',
                            name: found.name,
                            subtitle: `${found.state}, ${found.country}`,
                            stateCode: found.state,
                            lat: found.lat,
                            lng: found.lng,
                            parkRecord: found,
                        };
                        setSelectedPlace(place);
                        setFlyTarget({ lat: found.lat, lng: found.lng, zoom: 9 });
                    }
                }
            })
            .catch((e) => console.error('Failed to load parks.json:', e));
    }, [searchParams]);

    // Debounced OpenStreetMap Nominatim lookup for Counties & Cities
    useEffect(() => {
        const q = placeQuery.trim();
        if (q.length < 3) {
            setNominatimResults([]);
            setSearchingGeo(false);
            return;
        }

        let cancelled = false;
        setSearchingGeo(true);
        const timer = setTimeout(async () => {
            try {
                const url = `https://nominatim.openstreetmap.org/search?format=json&addressdetails=1&limit=5&countrycodes=us,ca&q=${encodeURIComponent(
                    q
                )}`;
                const res = await fetch(url, {
                    headers: { Accept: 'application/json' },
                });
                const data = await res.json();
                if (cancelled) return;

                const mapped: PlaceSearchResult[] = (data || [])
                    .map((item: any) => {
                        const addr = item.address || {};
                        const stateName = addr.state || '';
                        const matchedRegion = findStateCodeByNameOrCode(stateName);
                        const rawType = (item.addresstype || item.type || '').toLowerCase();
                        const kind: 'state' | 'county' | 'city' =
                            rawType === 'state' || rawType === 'province'
                                ? 'state'
                                : rawType === 'county' ||
                                  (item.name || '').toLowerCase().includes('county')
                                ? 'county'
                                : 'city';

                        let bounds: [[number, number], [number, number]] | undefined;
                        if (item.boundingbox && item.boundingbox.length === 4) {
                            const [south, north, west, east] = item.boundingbox.map(Number);
                            bounds = [
                                [south, west],
                                [north, east],
                            ];
                        }

                        return {
                            id: `geo-${item.place_id}`,
                            kind,
                            name: item.name || item.display_name.split(',')[0],
                            subtitle: [
                                addr.county && kind === 'city' ? addr.county : null,
                                matchedRegion?.code || stateName,
                                (addr.country_code || '').toUpperCase(),
                            ]
                                .filter(Boolean)
                                .join(' · '),
                            stateCode: matchedRegion?.code,
                            lat: Number(item.lat),
                            lng: Number(item.lon),
                            bounds,
                        };
                    })
                    // Filter out duplicates of instant state results
                    .filter((item: PlaceSearchResult) => item.kind !== 'state');

                setNominatimResults(mapped);
            } catch {
                if (!cancelled) setNominatimResults([]);
            } finally {
                if (!cancelled) setSearchingGeo(false);
            }
        }, 320);

        return () => {
            cancelled = true;
            clearTimeout(timer);
        };
    }, [placeQuery]);

    // Load User Observations (LocalStorage + Supabase)
    useEffect(() => {
        async function fetchObservations() {
            let allObs: any[] = [];

            try {
                const local = localStorage.getItem('local_observations');
                if (local) {
                    allObs = [...allObs, ...JSON.parse(local)];
                }
            } catch (e) {
                console.error('Error loading local observations:', e);
            }

            if (isDemoUser) {
                const demoObs = anidex
                    .filter((e) => typeof e.lat === 'number' && typeof e.lng === 'number')
                    .map((e) => {
                        const iso =
                            e.timestamp instanceof Date
                                ? e.timestamp.toISOString()
                                : new Date(e.timestamp).toISOString();
                        return {
                            id: e.id,
                            common_name: e.name,
                            species: e.name,
                            lat: e.lat,
                            lng: e.lng,
                            image_url: e.imageUrl,
                            confidence: e.confidence,
                            created_at: iso,
                            observed_at: iso,
                        };
                    });
                allObs = [...allObs, ...demoObs];
            } else if (user) {
                try {
                    const { data, error } = await supabase
                        .from('observations')
                        .select('*')
                        .eq('user_id', user.id)
                        .order('created_at', { ascending: false });

                    if (!error && data) {
                        const supabaseObs = data.map((obs) => ({
                            ...obs,
                            lat: obs.lat ?? obs.latitude,
                            lng: obs.lng ?? obs.longitude,
                            common_name: obs.species,
                        }));
                        allObs = [...allObs, ...supabaseObs];
                    }
                } catch (e) {
                    console.error('Error loading Supabase observations:', e);
                }
            }

            const uniqueObs = allObs.filter(
                (obs, index, self) =>
                    index ===
                    self.findIndex(
                        (t) => t.created_at === obs.created_at && t.lat === obs.lat
                    )
            );

            const enrichedObs = uniqueObs.map((obs) => {
                const info = allSpecies.find((s) => s.name === obs.common_name);
                return {
                    ...obs,
                    category: info?.category || 'Unknown',
                    class: obs.class || info?.taxonomy?.class || 'Unknown',
                };
            });

            setObservations(enrichedObs);
            setLoading(false);
        }

        if (allSpecies.length > 0 || !loading) {
            fetchObservations();
        }
    }, [user, isDemoUser, anidex, allSpecies]);

    const filteredObservations = useMemo(() => {
        return observations.filter((obs) => {
            const matchesClass = filterClass === 'All' || obs.class === filterClass;
            const matchesStatus =
                filterStatus === 'All' || obs.category === filterStatus;
            return matchesClass && matchesStatus;
        });
    }, [observations, filterClass, filterStatus]);

    const uniqueSpeciesCount = new Set(
        filteredObservations.map((o) => o.common_name || o.species)
    ).size;

    const stampedParkIds = useMemo(() => {
        const ids = new Set<number>();
        if (!parks.length) return ids;
        for (const obs of filteredObservations) {
            const m = findNearestPark(obs.lat, obs.lng, parks, 45);
            if (m) ids.add(m.park.id);
        }
        return ids;
    }, [filteredObservations, parks]);

    // Combine instant Park matches + instant State/Province matches + Nominatim County/City matches
    const combinedResults = useMemo(() => {
        const q = placeQuery.trim().toLowerCase();
        if (!q) return [];

        const stateMatches: PlaceSearchResult[] = NORTH_AMERICA_REGIONS.filter(
            (r) =>
                r.name.toLowerCase().includes(q) ||
                r.code.toLowerCase() === q
        )
            .slice(0, 4)
            .map((r) => ({
                id: `state-${r.code}`,
                kind: 'state',
                name: r.name,
                subtitle: `${r.code} · ${r.country === 'US' ? 'US State' : 'Canadian Province'}`,
                stateCode: r.code,
                lat: r.lat,
                lng: r.lng,
                bounds: r.bounds,
            }));

        const parkMatches: PlaceSearchResult[] = parks
            .filter(
                (p) =>
                    p.name.toLowerCase().includes(q) ||
                    p.state.toLowerCase() === q ||
                    `${p.name} ${p.state}`.toLowerCase().includes(q)
            )
            .slice(0, 5)
            .map((p) => ({
                id: `park-${p.id}`,
                kind: 'park',
                name: p.name,
                subtitle: `${p.state} · ${p.country}`,
                stateCode: p.state,
                lat: p.lat,
                lng: p.lng,
                parkRecord: p,
            }));

        return [...parkMatches, ...stateMatches, ...nominatimResults];
    }, [placeQuery, parks, nominatimResults]);

    const handleSelectPlace = (place: PlaceSearchResult) => {
        setSelectedPlace(place);
        setFlyTarget({
            lat: place.lat,
            lng: place.lng,
            zoom: place.kind === 'park' ? 9 : place.kind === 'city' ? 10 : 7,
            bounds: place.bounds,
        });
        setPlaceQuery('');
    };

    const handleSelectPark = (park: ParkRecord) => {
        handleSelectPlace({
            id: `park-${park.id}`,
            kind: 'park',
            name: park.name,
            subtitle: `${park.state} · ${park.country}`,
            stateCode: park.state,
            lat: park.lat,
            lng: park.lng,
            parkRecord: park,
        });
    };

    // Observations inside selected place (by bounding box if available, otherwise 55km radius)
    const selectedPlaceObs = useMemo(() => {
        if (!selectedPlace) return [];
        return filteredObservations.filter((o) => {
            if (!o.lat || !o.lng) return false;
            if (selectedPlace.bounds) {
                const [[s, w], [n, e]] = selectedPlace.bounds;
                return o.lat >= s && o.lat <= n && o.lng >= w && o.lng <= e;
            }
            return (
                haversineKm(o.lat, o.lng, selectedPlace.lat, selectedPlace.lng) <= 55
            );
        });
    }, [selectedPlace, filteredObservations]);

    // Fetch live Park / Region Field Checklist from /parks/checklist whenever selectedPlace changes (year-round for complete park fauna)
    useEffect(() => {
        if (!selectedPlace) {
            setChecklist([]);
            return;
        }
        let cancelled = false;
        setChecklistLoading(true);
        const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';
        fetch(
            `${API_BASE}/parks/checklist?lat=${selectedPlace.lat}&lng=${selectedPlace.lng}&month=0`
        )
            .then((r) => r.json())
            .then((data) => {
                if (!cancelled) {
                    setChecklist(data.species || []);
                    setChecklistLoading(false);
                }
            })
            .catch(() => {
                if (!cancelled) {
                    setChecklist([]);
                    setChecklistLoading(false);
                }
            });
        return () => {
            cancelled = true;
        };
    }, [selectedPlace]);

    // Fetch public community sightings near selectedPlace for Park Guestbook (Trail Register)
    useEffect(() => {
        if (!selectedPlace) {
            setCommunityPlaceObs([]);
            return;
        }
        let cancelled = false;
        async function loadGuestbook() {
            try {
                const { data: rawRows } = await supabase
                    .from('observations')
                    .select('id, user_id, species, image_url, observed_at, created_at, latitude, longitude, note')
                    .gte('latitude', selectedPlace!.lat - 0.5)
                    .lte('latitude', selectedPlace!.lat + 0.5)
                    .gte('longitude', selectedPlace!.lng - 0.6)
                    .lte('longitude', selectedPlace!.lng + 0.6)
                    .order('created_at', { ascending: false })
                    .limit(32);
                if (!rawRows || cancelled) return;

                const rows = rawRows
                    .filter(
                        (r: any) =>
                            typeof r.image_url === 'string' &&
                            r.image_url.length > 0 &&
                            !r.image_url.startsWith('blob:')
                    )
                    .slice(0, 18);

                const uids = Array.from(new Set(rows.map((r: any) => r.user_id).filter(Boolean)));
                const { data: profs } =
                    uids.length > 0
                        ? await supabase
                              .from('profiles')
                              .select('id, username, avatar_pika')
                              .in('id', uids)
                        : { data: [] as any[] };
                const pMap = new Map<string, any>();
                for (const p of profs || []) pMap.set(p.id, p);

                if (!cancelled) {
                    setCommunityPlaceObs(
                        rows.map((r: any) => {
                            const prof = pMap.get(r.user_id);
                            return {
                                id: r.id,
                                species: r.species,
                                image_url: r.image_url,
                                observed_at: r.observed_at || r.created_at,
                                username:
                                    prof?.username ||
                                    `ranger_${String(r.user_id || '').slice(0, 5)}`,
                                avatar_pika: prof?.avatar_pika || 'pika-face-friendly.png',
                                note: r.note,
                            };
                        })
                    );
                }
            } catch {
                if (!cancelled) setCommunityPlaceObs([]);
            }
        }
        loadGuestbook();
        return () => {
            cancelled = true;
        };
    }, [selectedPlace]);

    const guestbookEntries = useMemo(() => {
        const merged = [...communityPlaceObs];
        for (const o of selectedPlaceObs) {
            if (!merged.some((m) => String(m.id) === String(o.id))) {
                merged.push({
                    id: String(o.id),
                    species: o.common_name || o.species,
                    image_url: o.image_url || o.imageUrl,
                    observed_at: o.observed_at || o.created_at,
                    username: isDemoUser ? 'demo_ranger' : 'you',
                    avatar_pika: 'pika-face-friendly.png',
                    note: o.note,
                });
            }
        }
        return merged.sort(
            (a, b) =>
                new Date(b.observed_at).getTime() - new Date(a.observed_at).getTime()
        );
    }, [communityPlaceObs, selectedPlaceObs, isDemoUser]);

    // Known species in selected park / state / county / city (fallback if backend offline)
    const selectedPlaceKnownSpecies = useMemo(() => {
        if (!selectedPlace) return [];
        return allSpecies.filter((s) =>
            speciesMatchesPlace(s, selectedPlace.name, selectedPlace.stateCode)
        );
    }, [selectedPlace, allSpecies]);

    const filteredChecklist = useMemo(() => {
        return checklist.filter((sp) => {
            const unl = isUnlocked(sp.name);
            if (checklistFilter === 'inked') return unl;
            if (checklistFilter === 'uninked') return !unl;
            return true;
        });
    }, [checklist, checklistFilter, isUnlocked]);

    const placeBadgeLabel = (kind: PlaceSearchResult['kind']) => {
        switch (kind) {
            case 'park':
                return '🏞️ PARK';
            case 'state':
                return '🗺️ STATE';
            case 'county':
                return '🧭 COUNTY';
            case 'city':
                return '📍 CITY';
        }
    };

    const anidexLinkHref = selectedPlace
        ? selectedPlace.kind === 'park'
            ? `/anidex?park=${encodeURIComponent(selectedPlace.name)}${
                  selectedPlace.stateCode
                      ? `&state=${encodeURIComponent(selectedPlace.stateCode)}`
                      : ''
              }&lat=${selectedPlace.lat}&lng=${selectedPlace.lng}`
            : `/anidex?region=${encodeURIComponent(selectedPlace.name)}${
                  selectedPlace.stateCode
                      ? `&state=${encodeURIComponent(selectedPlace.stateCode)}`
                      : ''
              }&lat=${selectedPlace.lat}&lng=${selectedPlace.lng}`
        : '/anidex';

    return (
        <div className="w-full h-[100dvh] bg-[#EAE3D2] flex flex-col overflow-hidden">
            <AppHeader />

            <div className="relative flex-1 w-full overflow-hidden mb-[68px] md:mb-0">
                {/* ============================================================
                    TOP CONTROL BAR: PARK/STATE/COUNTY/CITY SEARCH + OVERLAYS
                   ============================================================ */}
                <div className="absolute top-2.5 sm:top-3.5 left-12 right-2.5 sm:left-14 sm:right-3.5 z-[1000] flex flex-wrap items-start justify-between gap-2 pointer-events-none">
                    {/* Left: Unified Location Search Box */}
                    <div className="relative w-full sm:w-96 pointer-events-auto">
                        <div className="flex items-center bg-[#FBF8F1] border-2 border-[#162A20] rounded-full tactile-shadow px-3.5 py-2">
                            <Search size={16} className="text-[#C84B31] shrink-0 mr-2" />
                            <input
                                type="text"
                                value={placeQuery}
                                onChange={(e) => setPlaceQuery(e.target.value)}
                                placeholder="Search parks, states, cities..."
                                className="w-full bg-transparent text-xs font-extrabold text-[#162A20] placeholder:text-[#5A655E] focus:outline-none"
                            />
                            {searchingGeo && (
                                <Loader2
                                    size={14}
                                    className="animate-spin text-[#C84B31] mr-1 shrink-0"
                                />
                            )}
                            {placeQuery && (
                                <button
                                    onClick={() => setPlaceQuery('')}
                                    className="text-[#5A655E] hover:text-[#162A20] ml-1 cursor-pointer"
                                >
                                    <X size={14} />
                                </button>
                            )}
                        </div>

                        {/* Autocomplete Dropdown (Parks + States + Counties + Cities) */}
                        {combinedResults.length > 0 && (
                            <div className="mt-1.5 bg-[#FBF8F1] border-2 border-[#162A20] rounded-2xl tactile-shadow-lg overflow-hidden max-h-80 overflow-y-auto">
                                {combinedResults.map((place) => {
                                    const isStamped =
                                        place.parkRecord &&
                                        stampedParkIds.has(place.parkRecord.id);
                                    return (
                                        <button
                                            key={place.id}
                                            onClick={() => handleSelectPlace(place)}
                                            className="w-full text-left px-4 py-2.5 hover:bg-[#F4DE9B] border-b border-[#162A20]/15 last:border-none flex items-center justify-between gap-2 transition-colors cursor-pointer"
                                        >
                                            <div className="flex items-center gap-2 min-w-0">
                                                <span className="px-1.5 py-0.5 rounded bg-[#EAE3D2] border border-[#162A20]/40 font-mono-tech text-[9px] font-extrabold text-[#162A20] shrink-0">
                                                    {placeBadgeLabel(place.kind)}
                                                </span>
                                                <span className="font-extrabold text-xs text-[#162A20] truncate">
                                                    {place.name}
                                                </span>
                                                {isStamped && (
                                                    <span className="px-1.5 py-0.5 rounded bg-[#234733] text-[#F4DE9B] font-mono-tech text-[9px] font-bold shrink-0">
                                                        STAMPED
                                                    </span>
                                                )}
                                            </div>
                                            <span className="font-mono-tech text-[10px] font-bold text-[#5A655E] shrink-0">
                                                {place.subtitle}
                                            </span>
                                        </button>
                                    );
                                })}
                            </div>
                        )}
                    </div>

                    {/* Right: Ecosystem Overlay Toggle + Park Patch Toggle + Class/Status Filters */}
                    <div className="flex flex-wrap items-center gap-2 pointer-events-auto ml-auto">
                        <button
                            onClick={() => setShowEcosystems(!showEcosystems)}
                            className={`tactile-btn px-2.5 sm:px-3.5 py-1.5 sm:py-2 rounded-full text-[11px] sm:text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 cursor-pointer ${
                                showEcosystems
                                    ? 'bg-[#234733] text-[#F4DE9B]'
                                    : 'bg-[#FBF8F1] text-[#162A20] hover:bg-[#F4DE9B]'
                            }`}
                        >
                            <Layers size={14} />
                            <span className="sm:hidden">{showEcosystems ? 'Biomes: ON' : 'Biomes'}</span>
                            <span className="hidden sm:inline">Ecosystems: {showEcosystems ? 'ON' : 'OFF'}</span>
                        </button>

                        <div className="relative">
                            <button
                                onClick={() => setIsFilterOpen(!isFilterOpen)}
                                className="tactile-btn bg-[#FBF8F1] hover:bg-[#F4DE9B] px-2.5 sm:px-3.5 py-1.5 sm:py-2 rounded-full text-[#162A20] text-[11px] sm:text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 cursor-pointer"
                            >
                                <Filter size={14} />
                                <span>Filters</span>
                                {(filterClass !== 'All' || filterStatus !== 'All') && (
                                    <span className="w-2 h-2 rounded-full bg-[#C84B31]" />
                                )}
                            </button>

                            {isFilterOpen && (
                                <div className="absolute right-0 mt-2 bg-[#FBF8F1] rounded-2xl border-2 border-[#162A20] tactile-shadow-lg p-3.5 min-w-[210px] space-y-3.5 max-h-[70vh] overflow-y-auto z-50">
                                    <div>
                                        <div className="font-mono-tech text-[10px] text-[#5A655E] font-extrabold px-2 mb-1 uppercase tracking-widest">
                                            By Taxonomic Class
                                        </div>
                                        <div className="space-y-1">
                                            {CLASSES.map((cls) => (
                                                <button
                                                    key={cls}
                                                    onClick={() => setFilterClass(cls)}
                                                    className={`w-full text-left px-3 py-1.5 rounded-lg text-xs font-bold transition-colors cursor-pointer flex items-center gap-2 ${
                                                        filterClass === cls
                                                            ? 'bg-[#162A20] text-[#F4DE9B]'
                                                            : 'hover:bg-[#F7F3E8] text-[#162A20]'
                                                    }`}
                                                >
                                                    <ClassIcon taxonClass={cls} size={13} />
                                                    <span>{cls}</span>
                                                </button>
                                            ))}
                                        </div>
                                    </div>

                                    <div className="w-full h-0.5 bg-[#162A20]/15" />

                                    <div>
                                        <div className="font-mono-tech text-[10px] text-[#5A655E] font-extrabold px-2 mb-1 uppercase tracking-widest">
                                            By Native Status
                                        </div>
                                        <div className="space-y-1">
                                            {STATUSES.map((stat) => (
                                                <button
                                                    key={stat}
                                                    onClick={() => setFilterStatus(stat)}
                                                    className={`w-full text-left px-3 py-1.5 rounded-lg text-xs font-bold transition-colors cursor-pointer ${
                                                        filterStatus === stat
                                                            ? 'bg-[#C84B31] text-[#FBF8F1]'
                                                            : 'hover:bg-[#F7F3E8] text-[#162A20]'
                                                    }`}
                                                >
                                                    {stat}
                                                </button>
                                            ))}
                                        </div>
                                    </div>
                                </div>
                            )}
                        </div>
                    </div>
                </div>

                {/* ============================================================
                    REAL LEAFLET MAP CANVAS
                   ============================================================ */}
                <div className="w-full h-full relative z-0">
                    <ObservationsMap
                        observations={filteredObservations}
                        parks={parks}
                        showEcosystems={showEcosystems}
                        selectedPlace={selectedPlace}
                        flyTarget={flyTarget}
                        onSelectPark={handleSelectPark}
                    />
                </div>

                {/* ============================================================
                    SELECTED REGION / PARK SPOTLIGHT DRAWER (M2)
                   ============================================================ */}
                {selectedPlace && (
                    <div className="absolute bottom-2.5 md:bottom-6 left-2.5 right-2.5 sm:left-auto sm:right-4 sm:w-96 z-[1000] bg-[#FBF8F1] rounded-2xl border-2 border-[#162A20] tactile-shadow-lg overflow-hidden">
                        <div className="bg-[#162A20] text-[#F4DE9B] px-4 py-3 flex items-center justify-between border-b-2 border-[#162A20]">
                            <div>
                                <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-widest text-[#C84B31] block">
                                    {placeBadgeLabel(selectedPlace.kind)} · {selectedPlace.subtitle}
                                </span>
                                <h3 className="font-editorial text-2xl text-[#FBF8F1] leading-none mt-0.5">
                                    {selectedPlace.name}
                                </h3>
                            </div>
                            <button
                                onClick={() => setSelectedPlace(null)}
                                className="w-8 h-8 rounded-full bg-[#FBF8F1] text-[#162A20] font-bold flex items-center justify-center cursor-pointer shrink-0"
                            >
                                ✕
                            </button>
                        </div>

                        <div className="p-3.5 sm:p-4 space-y-3 sm:space-y-3.5 max-h-[44dvh] md:max-h-[52vh] overflow-y-auto overscroll-contain">
                            <div className="grid grid-cols-2 gap-2.5">
                                <div className="bg-[#F7F3E8] p-2.5 rounded-xl border border-[#162A20]">
                                    <span className="font-mono-tech text-[9px] font-bold uppercase text-[#5A655E] block">
                                        Your Local Polaroids
                                    </span>
                                    <span className="font-mono-tech text-lg font-extrabold text-[#C84B31]">
                                        {selectedPlaceObs.length} Logged
                                    </span>
                                </div>
                                <div className="bg-[#F7F3E8] p-2.5 rounded-xl border border-[#162A20]">
                                    <span className="font-mono-tech text-[9px] font-bold uppercase text-[#5A655E] block">
                                        Field Checklist
                                    </span>
                                    <span className="font-mono-tech text-lg font-extrabold text-[#162A20]">
                                        {checklist.length > 0
                                            ? `${checklist.length} Species`
                                            : `${selectedPlaceKnownSpecies.length} Species`}
                                    </span>
                                </div>
                            </div>

                            {/* Panel View Toggle: Field Checklist vs Park Guestbook */}
                            <div className="grid grid-cols-2 gap-1.5 bg-[#EAE3D2] p-1 rounded-full border border-[#162A20]">
                                <button
                                    type="button"
                                    onClick={() => setPlacePanelTab('checklist')}
                                    className={`py-1 px-2.5 rounded-full font-mono-tech text-[10px] font-extrabold uppercase tracking-wider cursor-pointer transition-colors ${
                                        placePanelTab === 'checklist'
                                            ? 'bg-[#162A20] text-[#F4DE9B]'
                                            : 'text-[#162A20] hover:bg-[#FBF8F1]/60'
                                    }`}
                                >
                                    Checklist
                                </button>
                                <button
                                    type="button"
                                    onClick={() => setPlacePanelTab('guestbook')}
                                    className={`py-1 px-2.5 rounded-full font-mono-tech text-[10px] font-extrabold uppercase tracking-wider cursor-pointer transition-colors ${
                                        placePanelTab === 'guestbook'
                                            ? 'bg-[#C84B31] text-[#FBF8F1]'
                                            : 'text-[#162A20] hover:bg-[#FBF8F1]/60'
                                    }`}
                                >
                                    Guestbook ({guestbookEntries.length})
                                </button>
                            </div>

                            {placePanelTab === 'guestbook' ? (
                                guestbookEntries.length > 0 ? (
                                    <div className="space-y-2 max-h-52 overflow-y-auto pr-1">
                                        {guestbookEntries.map((g) => (
                                            <Link
                                                key={g.id}
                                                href={`/anidex?species=${encodeURIComponent(g.species)}`}
                                                className="flex items-center gap-2.5 p-2 rounded-xl bg-[#F7F3E8] hover:bg-[#F4DE9B]/45 border border-[#162A20] transition-colors"
                                            >
                                                <img
                                                    src={g.image_url || speciesThumbUrl(g.species)}
                                                    alt={g.species}
                                                    onError={(e) => {
                                                        const img = e.currentTarget;
                                                        const fallback = speciesThumbUrl(g.species);
                                                        if (img.src !== fallback) img.src = fallback;
                                                    }}
                                                    className="w-11 h-11 rounded-lg object-cover border border-[#162A20] bg-[#EAE3D2] shrink-0"
                                                />
                                                <div className="min-w-0 flex-1">
                                                    <div className="flex items-center justify-between gap-1">
                                                        <p className="text-xs font-extrabold text-[#162A20] truncate">
                                                            {g.species}
                                                        </p>
                                                        <span className="font-mono-tech text-[9px] text-[#5A655E] shrink-0">
                                                            {new Date(g.observed_at).toLocaleDateString(undefined, {
                                                                month: 'short',
                                                                day: 'numeric',
                                                            })}
                                                        </span>
                                                    </div>
                                                    <p className="font-mono-tech text-[10px] font-bold text-[#C84B31] flex items-center gap-1">
                                                        <Users size={9} />
                                                        <span>@{g.username}</span>
                                                    </p>
                                                    {g.note && (
                                                        <p className="text-[10px] italic text-[#5A655E] truncate">
                                                            &ldquo;{g.note}&rdquo;
                                                        </p>
                                                    )}
                                                </div>
                                            </Link>
                                        ))}
                                    </div>
                                ) : (
                                    <div className="bg-[#F7F3E8] rounded-xl border border-dashed border-[#162A20]/35 p-4 text-center space-y-2">
                                        <p className="text-xs font-bold text-[#162A20]">
                                            No Trail Register entries here yet
                                        </p>
                                        <p className="text-[11px] text-[#5A655E]">
                                            Be the first Ranger to stamp a sighting in{' '}
                                            {selectedPlace.name}.
                                        </p>
                                        <Link
                                            href="/spot"
                                            className="inline-flex items-center gap-1 px-3 py-1 rounded-full bg-[#C84B31] text-[#FBF8F1] font-mono-tech text-[10px] font-extrabold uppercase"
                                        >
                                            <Camera size={11} />
                                            <span>Spot Here</span>
                                        </Link>
                                    </div>
                                )
                            ) : checklistLoading ? (
                                <div className="py-4 text-center font-mono-tech text-[11px] text-[#5A655E] flex items-center justify-center gap-2">
                                    <Loader2 size={14} className="animate-spin text-[#C84B31]" />
                                    <span>Loading seasonal field checklist...</span>
                                </div>
                            ) : checklist.length > 0 ? (
                                <div className="space-y-2">
                                    <div className="flex items-center justify-between gap-2">
                                        <p className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E]">
                                            Field Checklist (This Month):
                                        </p>
                                        <div className="flex gap-1">
                                            {(['all', 'uninked', 'inked'] as const).map((tab) => (
                                                <button
                                                    key={tab}
                                                    onClick={() => setChecklistFilter(tab)}
                                                    className={`px-2 py-0.5 rounded-full text-[9px] font-mono-tech font-extrabold uppercase border border-[#162A20] cursor-pointer ${
                                                        checklistFilter === tab
                                                            ? 'bg-[#162A20] text-[#F4DE9B]'
                                                            : 'bg-[#F7F3E8] text-[#162A20]'
                                                    }`}
                                                >
                                                    {tab === 'uninked' ? 'Un-inked' : tab}
                                                </button>
                                            ))}
                                        </div>
                                    </div>
                                    <div className="space-y-1.5 max-h-48 overflow-y-auto pr-1">
                                        {filteredChecklist.slice(0, 14).map((sp) => {
                                            const unl = isUnlocked(sp.name);
                                            return (
                                                <Link
                                                    key={sp.name}
                                                    href={`/anidex?species=${encodeURIComponent(sp.name)}`}
                                                    className={`flex items-center justify-between gap-2 px-2.5 py-1.5 rounded-xl border border-[#162A20] transition-colors ${
                                                        unl
                                                            ? 'bg-[#F4DE9B] text-[#162A20]'
                                                            : 'bg-[#F7F3E8] hover:bg-[#EAE3D2] text-[#162A20]'
                                                    }`}
                                                >
                                                    <div className="flex items-center gap-2 min-w-0">
                                                        <img
                                                            src={
                                                                unl
                                                                    ? speciesThumbUrl(sp.name)
                                                                    : speciesSilhouetteUrl(sp.name)
                                                            }
                                                            alt={sp.name}
                                                            loading="lazy"
                                                            className="w-6 h-6 object-contain shrink-0"
                                                        />
                                                        <div className="min-w-0">
                                                            <p className="text-xs font-extrabold truncate leading-tight">
                                                                {sp.name}
                                                            </p>
                                                            <p className="text-[9px] font-mono-tech text-[#5A655E]">
                                                                {sp.count} logged nearby
                                                            </p>
                                                        </div>
                                                    </div>
                                                    {sp.rare_location ? (
                                                        <span className="px-1.5 py-0.5 rounded font-mono-tech text-[9px] font-extrabold uppercase shrink-0 border border-[#C84B31] bg-[#F5DFD8] text-[#A83820]">
                                                            Rare Here
                                                        </span>
                                                    ) : (
                                                        <span className="px-1.5 py-0.5 rounded font-mono-tech text-[9px] font-extrabold uppercase shrink-0 border border-[#162A20]/40 bg-[#234733] text-[#F4DE9B]">
                                                            In Range
                                                        </span>
                                                    )}
                                                </Link>
                                            );
                                        })}
                                    </div>
                                </div>
                            ) : selectedPlaceKnownSpecies.length > 0 ? (
                                <div>
                                    <p className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E] mb-1.5">
                                        Signature Species in {selectedPlace.name}:
                                    </p>
                                    <div className="flex flex-wrap gap-1.5">
                                        {selectedPlaceKnownSpecies.slice(0, 8).map((sp) => {
                                            const unl = isUnlocked(sp.name);
                                            return (
                                                <Link
                                                    key={sp.name}
                                                    href={`/anidex?species=${encodeURIComponent(sp.name)}`}
                                                    className={`px-2.5 py-1 rounded-full border border-[#162A20] text-[11px] font-extrabold flex items-center gap-1.5 ${
                                                        unl
                                                            ? 'bg-[#F4DE9B] text-[#162A20]'
                                                            : 'bg-[#F7F3E8] text-[#5A655E]'
                                                    }`}
                                                >
                                                    <img
                                                        src={
                                                            unl
                                                                ? speciesThumbUrl(sp.name)
                                                                : speciesSilhouetteUrl(sp.name)
                                                        }
                                                        alt={sp.name}
                                                        loading="lazy"
                                                        className="w-4 h-4 object-contain"
                                                    />
                                                    <span>{sp.name}</span>
                                                </Link>
                                            );
                                        })}
                                    </div>
                                </div>
                            ) : null}

                            <div className="flex items-center gap-2 pt-1">
                                <Link
                                    href={anidexLinkHref}
                                    className="flex-1 tactile-btn py-2.5 px-4 rounded-full bg-[#C84B31] text-[#FBF8F1] text-xs font-extrabold uppercase tracking-wider flex items-center justify-center gap-1.5"
                                >
                                    <BookOpen size={14} />
                                    <span>Filter AniDex to {selectedPlace.name} →</span>
                                </Link>
                                <a
                                    href={`https://www.google.com/maps/search/?api=1&query=${selectedPlace.lat},${selectedPlace.lng}`}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="tactile-btn py-2.5 px-3.5 rounded-full bg-[#F7F3E8] text-[#162A20] text-xs font-extrabold uppercase tracking-wider flex items-center gap-1"
                                >
                                    <ExternalLink size={13} />
                                </a>
                            </div>
                        </div>
                    </div>
                )}

                {/* ============================================================
                    ECOSYSTEM OVERLAY LEGEND (WHEN TOGGLED ON)
                   ============================================================ */}
                {showEcosystems && !selectedPlace && (
                    <div className="absolute bottom-3 md:bottom-6 left-3 right-3 sm:left-auto sm:right-4 z-[1000] bg-[#FBF8F1]/95 backdrop-blur-xs p-3.5 rounded-2xl border-2 border-[#162A20] tactile-shadow sm:max-w-sm">
                        <div className="flex items-center justify-between gap-2 mb-2">
                            <p className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#162A20]">
                                North American Biomes (Click to Filter Deck)
                            </p>
                            <button
                                type="button"
                                onClick={() => setShowEcosystems(false)}
                                className="sm:hidden w-6 h-6 rounded-full bg-[#EAE3D2] text-[#162A20] text-xs font-bold flex items-center justify-center cursor-pointer shrink-0"
                                aria-label="Close biomes legend"
                            >
                                ✕
                            </button>
                        </div>
                        <div className="grid grid-cols-3 gap-1.5">
                            {ECOSYSTEM_LIST.map((eco) => (
                                <Link
                                    key={eco.id}
                                    href={`/anidex?ecosystem=${eco.id}`}
                                    className="px-2 py-1 rounded-lg border border-[#162A20] bg-[#F7F3E8] hover:bg-[#F4DE9B] text-[10px] font-extrabold text-[#162A20] flex items-center gap-1.5 truncate"
                                >
                                    <BiomeIcon id={eco.id} size={13} />
                                    <span className="truncate">{eco.shortName}</span>
                                </Link>
                            ))}
                        </div>
                    </div>
                )}

                {/* ============================================================
                    BOTTOM-LEFT ATLAS STATS STAMP
                   ============================================================ */}
                <div
                    className={`absolute bottom-3 md:bottom-6 left-3 md:left-4 z-[1000] pointer-events-auto ${
                        selectedPlace || showEcosystems ? 'hidden md:block' : ''
                    }`}
                >
                    <div className="bg-[#FBF8F1] px-3 py-1.5 sm:px-4 sm:py-2.5 rounded-2xl border-2 border-[#162A20] tactile-shadow flex items-center gap-3 sm:gap-4">
                        <div className="text-center">
                            <p className="font-mono-tech text-[8px] sm:text-[9px] text-[#5A655E] uppercase font-extrabold tracking-widest">
                                Polaroids
                            </p>
                            <p className="font-mono-tech text-sm sm:text-lg font-extrabold text-[#162A20]">
                                {filteredObservations.length}
                            </p>
                        </div>
                        <div className="w-0.5 h-6 sm:h-7 bg-[#162A20]/20"></div>
                        <div className="text-center">
                            <p className="font-mono-tech text-[8px] sm:text-[9px] text-[#5A655E] uppercase font-extrabold tracking-widest">
                                Species
                            </p>
                            <p className="font-mono-tech text-sm sm:text-lg font-extrabold text-[#C84B31]">
                                {uniqueSpeciesCount}
                            </p>
                        </div>
                        <div className="w-0.5 h-6 sm:h-7 bg-[#162A20]/20"></div>
                        <div className="text-center">
                            <p className="font-mono-tech text-[8px] sm:text-[9px] text-[#5A655E] uppercase font-extrabold tracking-widest">
                                Parks Stamped
                            </p>
                            <p className="font-mono-tech text-sm sm:text-lg font-extrabold text-[#234733]">
                                {stampedParkIds.size}
                            </p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    );
}

export default function MapPage() {
    return (
        <Suspense
            fallback={
                <div className="w-full h-screen bg-[#EAE3D2] flex flex-col items-center justify-center font-mono-tech text-xs font-bold uppercase text-[#162A20]">
                    <img
                        src="/mascot/pika-hopping.png"
                        alt="Loading Atlas"
                        className="w-14 h-14 object-contain mb-2"
                    />
                    <span>Loading Field Atlas...</span>
                </div>
            }
        >
            <MapPageContent />
        </Suspense>
    );
}
