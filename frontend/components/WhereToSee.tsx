'use client';

import { useState, useEffect } from 'react';
import axios from 'axios';
import Link from 'next/link';
import {
    Loader2,
    Navigation,
    Trees,
    Calendar,
    Info,
    MapPin,
    Sparkles,
    ChevronDown,
    ChevronUp,
} from 'lucide-react';

interface WhereToSeeProps {
    taxonId?: number;
    userLat?: number;
    userLng?: number;
    staticHotspots?: string[];
}

interface Park {
    id: number;
    name: string;
    state: string;
    country: string;
    type?: string;
    lat: number;
    lng: number;
}

interface ParkWithCount extends Park {
    observationCount: number;
    distance: number;
    recentObsDate?: string;
    spotability?: string;
    peakMonths?: string;
}

const RADIUS_OPTIONS = [
    { label: '25 mi', value: 40, km: 40 },
    { label: '50 mi', value: 80, km: 80 },
    { label: '100 mi', value: 160, km: 160 },
    { label: '250 mi', value: 400, km: 400 },
    { label: '500 mi', value: 800, km: 800 },
    { label: 'All US', value: 5000, km: 5000 },
    { label: 'North America', value: 0, km: 99999 },
];

const PARK_TYPES = [
    'All',
    'National Park',
    'Wildlife Refuge',
    'State Park',
    'County Preserve',
];

const MONTH_LABELS = [
    'Year-Round',
    'Jan',
    'Feb',
    'Mar',
    'Apr',
    'May',
    'Jun',
    'Jul',
    'Aug',
    'Sep',
    'Oct',
    'Nov',
    'Dec',
];

export default function WhereToSee({
    taxonId,
    userLat,
    userLng,
    staticHotspots = [],
}: WhereToSeeProps) {
    const hasLocation = !!(userLat && userLng);
    const currentMonth = new Date().getMonth() + 1;
    const [radius, setRadius] = useState(hasLocation ? 400 : 5000);
    const [selectedMonth, setSelectedMonth] = useState<number>(0);
    const [parkTypeFilter, setParkTypeFilter] = useState<string>('All');
    const [showAllParks, setShowAllParks] = useState<boolean>(false);
    const [parks, setParks] = useState<Park[]>([]);
    const [rawResults, setRawResults] = useState<ParkWithCount[]>([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);
    const [totalObsFetched, setTotalObsFetched] = useState(0);

    useEffect(() => {
        axios
            .get('/parks.json')
            .then((res) => setParks(res.data))
            .catch(() => {});
    }, []);

    const getDistanceKm = (lat1: number, lng1: number, lat2: number, lng2: number) => {
        const R = 6371;
        const dLat = ((lat2 - lat1) * Math.PI) / 180;
        const dLng = ((lng2 - lng1) * Math.PI) / 180;
        const a =
            Math.sin(dLat / 2) * Math.sin(dLat / 2) +
            Math.cos((lat1 * Math.PI) / 180) *
                Math.cos((lat2 * Math.PI) / 180) *
                Math.sin(dLng / 2) *
                Math.sin(dLng / 2);
        return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
    };

    const kmToMiles = (km: number) => km * 0.621371;

    const currentOption = RADIUS_OPTIONS.find((r) => r.value === radius);
    const isGlobal = currentOption?.label === 'North America';
    const isUS = currentOption?.label === 'All US';

    useEffect(() => {
        setShowAllParks(false);
    }, [taxonId, selectedMonth, parkTypeFilter, radius]);

    useEffect(() => {
        const fetchParks = async () => {
            if (!taxonId) {
                setLoading(false);
                return;
            }
            setLoading(true);
            setError(null);

            try {
                const API_BASE = process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';
                const params = new URLSearchParams({
                    taxon_id: String(taxonId),
                    month: String(selectedMonth),
                });
                if (parkTypeFilter !== 'All') {
                    params.set('park_type', parkTypeFilter);
                }
                if (isUS) {
                    params.set('country', 'US');
                }
                if (!isGlobal && !isUS && userLat && userLng) {
                    params.set('lat', String(userLat));
                    params.set('lng', String(userLng));
                    params.set('radius_km', String(currentOption?.km || 400));
                }

                const res = await axios.get(
                    `${API_BASE}/parks/recent-sightings?${params.toString()}`
                );
                const results = (res.data.results || []) as ParkWithCount[];
                setTotalObsFetched(res.data.total_observations_scanned || 0);

                results.forEach((p) => {
                    p.distance =
                        userLat && userLng
                            ? getDistanceKm(userLat, userLng, p.lat, p.lng)
                            : 0;
                });

                setRawResults(results);
            } catch (e) {
                console.error('Failed to load park data:', e);
                setError('Live park radar offline — showing curated National Park hotspots above.');
            }
            setLoading(false);
        };

        fetchParks();
    }, [taxonId, selectedMonth, parkTypeFilter, radius, isGlobal, isUS, userLat, userLng]);

    const cappedResults = rawResults
        .filter((p) => {
            if (parkTypeFilter !== 'All') {
                const pt = (p.type || '').toLowerCase();
                if (parkTypeFilter === 'County Preserve') {
                    if (!pt.includes('county') && !pt.includes('regional')) return false;
                } else if (!pt.includes(parkTypeFilter.toLowerCase())) {
                    return false;
                }
            }
            if (!isGlobal && !isUS) {
                if (!userLat || !userLng) return false;
                return p.distance <= (currentOption?.km || 400);
            }
            if (isUS) return p.country === 'US';
            return true;
        })
        .slice(0, 15);

    const parkResults = showAllParks ? cappedResults : cappedResults.slice(0, 5);

    const spotabilityStyle = (tier?: string) => {
        switch (tier) {
            case 'Abundant':
                return 'bg-[#234733] text-[#F4DE9B]';
            case 'Common':
                return 'bg-[#F4DE9B] text-[#162A20]';
            case 'Sporadic':
            case 'Occasional':
            case 'Uncommon':
                return 'bg-[#EAE3D2] text-[#162A20]';
            default:
                return 'bg-[#F7F3E8] text-[#5A655E]';
        }
    };

    return (
        <div className="p-5 sm:p-6 bg-[#FBF8F1] text-[#162A20]">
            {/* Curated Signature Parks */}
            {staticHotspots.length > 0 && (
                <div className="mb-5 p-4 rounded-xl bg-[#F7F3E8] border-2 border-[#162A20] tactile-shadow-sm">
                    <div className="flex items-center gap-2 mb-2.5">
                        <Sparkles size={15} className="text-[#C84B31]" />
                        <span className="font-mono-tech text-[11px] font-extrabold uppercase tracking-wider text-[#162A20]">
                            Prime Field Guide Hotspots
                        </span>
                    </div>
                    <div className="flex flex-wrap gap-2">
                        {staticHotspots.map((spot, idx) => {
                            const matchedPark = parks.find((p) =>
                                spot.toLowerCase().includes(p.name.replace(' NP', '').toLowerCase())
                            );
                            return (
                                <Link
                                    key={idx}
                                    href={
                                        matchedPark
                                            ? `/map?park=${encodeURIComponent(matchedPark.name)}`
                                            : `/map?search=${encodeURIComponent(spot)}`
                                    }
                                    className="tactile-btn px-3 py-1.5 rounded-full bg-[#F4DE9B] hover:bg-[#E8B84B] text-[#162A20] text-xs font-extrabold flex items-center gap-1.5"
                                >
                                    <span>🏞️ {spot}</span>
                                    <span className="text-[10px] opacity-75">→ Map</span>
                                </Link>
                            );
                        })}
                    </div>
                </div>
            )}

            {/* Header + Empirical Grid Stats */}
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-3">
                <h3 className="font-editorial text-2xl text-[#162A20] flex items-center gap-2">
                    <Trees size={20} className="text-[#234733]" />
                    <span>Spotability Radar (8,700+ Parks &amp; Preserves)</span>
                </h3>
                <p className="text-[11px] font-mono-tech text-[#5A655E] flex items-center gap-1">
                    <Info size={13} className="shrink-0 text-[#C84B31]" />
                    <span>
                        {totalObsFetched > 0
                            ? `${totalObsFetched.toLocaleString()} empirical sightings indexed`
                            : 'Seasonal empirical grid'}
                    </span>
                </p>
            </div>

            {/* Season / Month Selector + Park Type Filter */}
            <div className="flex flex-wrap items-center gap-2 mb-3">
                <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E]">
                    Season:
                </span>
                <button
                    onClick={() => setSelectedMonth(currentMonth)}
                    className={`px-3 py-1 rounded-full text-xs font-extrabold border-2 border-[#162A20] cursor-pointer ${
                        selectedMonth === currentMonth
                            ? 'bg-[#C84B31] text-[#FBF8F1] tactile-shadow-sm'
                            : 'bg-[#F7F3E8] text-[#162A20]'
                    }`}
                >
                    📅 This Month ({MONTH_LABELS[currentMonth]})
                </button>
                <button
                    onClick={() => setSelectedMonth(0)}
                    className={`px-3 py-1 rounded-full text-xs font-extrabold border-2 border-[#162A20] cursor-pointer ${
                        selectedMonth === 0
                            ? 'bg-[#162A20] text-[#F4DE9B] tactile-shadow-sm'
                            : 'bg-[#F7F3E8] text-[#162A20]'
                    }`}
                >
                    🗓️ Year-Round
                </button>
                <select
                    value={selectedMonth}
                    onChange={(e) => setSelectedMonth(Number(e.target.value))}
                    className="px-2.5 py-1 rounded-full text-xs font-mono-tech font-bold bg-[#FBF8F1] border-2 border-[#162A20] text-[#162A20] cursor-pointer"
                >
                    {MONTH_LABELS.map((label, idx) => (
                        <option key={label} value={idx}>
                            {idx === 0 ? 'All Months' : `Month: ${label}`}
                        </option>
                    ))}
                </select>
            </div>

            {/* Park Type Pills */}
            <div className="flex flex-wrap items-center gap-1.5 mb-3">
                <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E] mr-1">
                    Type:
                </span>
                {PARK_TYPES.map((pt) => (
                    <button
                        key={pt}
                        onClick={() => setParkTypeFilter(pt)}
                        className={`px-2.5 py-1 rounded-full text-[11px] font-bold border border-[#162A20] cursor-pointer ${
                            parkTypeFilter === pt
                                ? 'bg-[#F4DE9B] text-[#162A20] font-extrabold tactile-shadow-sm'
                                : 'bg-[#FBF8F1] text-[#5A655E] hover:text-[#162A20]'
                        }`}
                    >
                        {pt}
                    </button>
                ))}
            </div>

            {/* Radius Filter Pills */}
            <div className="flex flex-wrap gap-1.5 mb-5">
                {RADIUS_OPTIONS.map((opt) => {
                    const isLocalOption =
                        opt.label !== 'All US' && opt.label !== 'North America';
                    const isDisabled = isLocalOption && !hasLocation;
                    const isActive = radius === opt.value;
                    return (
                        <button
                            key={opt.value}
                            onClick={() => !isDisabled && setRadius(opt.value)}
                            disabled={isDisabled}
                            title={isDisabled ? 'Enable location for local radius search' : ''}
                            className={`px-3 py-1 rounded-full text-xs font-extrabold uppercase tracking-wider border-2 border-[#162A20] transition-all cursor-pointer ${
                                isActive
                                    ? 'bg-[#162A20] text-[#F4DE9B] tactile-shadow-sm'
                                    : isDisabled
                                    ? 'bg-[#EAE3D2]/50 text-[#5A655E]/40 border-[#162A20]/20 cursor-not-allowed'
                                    : 'bg-[#F7F3E8] text-[#162A20] hover:bg-[#F4DE9B]'
                            }`}
                        >
                            {opt.label}
                        </button>
                    );
                })}
            </div>

            {/* Results */}
            {loading ? (
                <div className="flex items-center justify-center py-10 bg-[#F7F3E8] rounded-xl border-2 border-dashed border-[#162A20]/30">
                    <Loader2 className="animate-spin text-[#C84B31]" size={22} />
                    <span className="ml-2.5 text-xs font-mono-tech font-bold uppercase tracking-wider text-[#5A655E]">
                        Scoring 8,700+ National, Refuge, State & County Parks...
                    </span>
                </div>
            ) : error ? (
                <div className="p-4 rounded-xl bg-[#F4DE9B]/40 border-2 border-[#162A20] text-xs font-bold text-[#162A20] text-center">
                    {error}
                </div>
            ) : cappedResults.length === 0 ? (
                <div className="text-center py-8 bg-[#F7F3E8] rounded-xl border-2 border-dashed border-[#162A20]/30">
                    <Trees size={32} className="mx-auto mb-2 text-[#5A655E]" />
                    <p className="font-bold text-sm text-[#162A20]">
                        No parks match this radius / type / month filter
                    </p>
                    <p className="text-xs text-[#5A655E] mt-1">
                        Try switching to <span className="font-bold">Year-Round</span>,{' '}
                        <span className="font-bold">All</span> park types, or{' '}
                        <span className="font-bold">All US</span>
                    </p>
                </div>
            ) : (
                <div className="space-y-2.5">
                    <div className={showAllParks ? 'max-h-[340px] overflow-y-auto pr-1 space-y-2' : 'space-y-2'}>
                        {parkResults.map((park, i) => (
                            <div
                                key={`${park.id}-${i}`}
                                className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 bg-[#F7F3E8] p-3 rounded-xl border-2 border-[#162A20] tactile-shadow-sm"
                            >
                                <div className="flex items-center gap-3">
                                    <div className="w-8 h-8 bg-[#162A20] text-[#F4DE9B] rounded-lg border border-[#162A20] flex items-center justify-center font-mono-tech font-extrabold text-xs shrink-0">
                                        #{i + 1}
                                    </div>
                                    <div>
                                        <div className="flex flex-wrap items-center gap-1.5">
                                            <p className="font-extrabold text-sm text-[#162A20]">
                                                {park.name}
                                            </p>
                                            <span className="px-2 py-0.5 rounded-full bg-[#EAE3D2] border border-[#162A20] font-mono-tech text-[10px] font-bold">
                                                {park.state}
                                            </span>
                                            {park.type && (
                                                <span className="px-2 py-0.5 rounded-full bg-[#FBF8F1] border border-[#162A20]/50 font-mono-tech text-[9px] font-bold text-[#5A655E]">
                                                    {park.type}
                                                </span>
                                            )}
                                            {park.spotability && (
                                                <span
                                                    className={`px-2 py-0.5 rounded-full border border-[#162A20] font-mono-tech text-[9px] font-extrabold uppercase ${spotabilityStyle(
                                                        park.spotability
                                                    )}`}
                                                >
                                                    {park.spotability}
                                                </span>
                                            )}
                                        </div>
                                        <div className="flex flex-wrap items-center gap-3 text-xs text-[#5A655E] mt-0.5 font-mono-tech">
                                            <span className="font-bold text-[#234733] flex items-center gap-1">
                                                <Calendar size={11} />
                                                Peak: {park.peakMonths || 'Year-Round'}
                                            </span>
                                            <span>Index: {park.observationCount.toLocaleString()}</span>
                                            {park.distance > 0 && (
                                                <span className="flex items-center gap-1">
                                                    <Navigation size={11} />
                                                    {kmToMiles(park.distance).toFixed(0)} mi away
                                                </span>
                                            )}
                                        </div>
                                    </div>
                                </div>

                                <div className="flex items-center gap-2 self-end sm:self-center">
                                    <Link
                                        href={`/map?park=${encodeURIComponent(park.name)}`}
                                        className="tactile-btn px-3 py-1.5 bg-[#F4DE9B] hover:bg-[#E8B84B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider rounded-full flex items-center gap-1"
                                    >
                                        <MapPin size={12} />
                                        <span>Checklist</span>
                                    </Link>
                                    <a
                                        href={`https://www.google.com/maps/search/?api=1&query=${park.lat},${park.lng}`}
                                        target="_blank"
                                        rel="noopener noreferrer"
                                        className="tactile-btn px-3 py-1.5 bg-[#C84B31] text-[#FBF8F1] text-xs font-extrabold uppercase tracking-wider rounded-full"
                                    >
                                        Directions ↗
                                    </a>
                                </div>
                            </div>
                        ))}
                    </div>

                    {cappedResults.length > 5 && (
                        <button
                            onClick={() => setShowAllParks(!showAllParks)}
                            className="w-full py-2 px-4 rounded-xl bg-[#F7F3E8] hover:bg-[#F4DE9B] border-2 border-[#162A20] text-[#162A20] font-mono-tech text-xs font-extrabold uppercase tracking-wider flex items-center justify-center gap-1.5 cursor-pointer"
                        >
                            {showAllParks ? (
                                <>
                                    <ChevronUp size={14} />
                                    <span>Collapse to Top 5</span>
                                </>
                            ) : (
                                <>
                                    <ChevronDown size={14} />
                                    <span>Show {cappedResults.length - 5} More Parks</span>
                                </>
                            )}
                        </button>
                    )}
                </div>
            )}
        </div>
    );
}
