'use client';

import { useState, useEffect, useMemo } from 'react';
import Link from 'next/link';
import {
    Camera,
    BookOpen,
    Compass,
    MapPin,
    Sparkles,
    Users,
    Calendar,
    ArrowRight,
    CheckCircle,
} from 'lucide-react';
import WelcomeOverlay from '@/components/WelcomeOverlay';
import AppHeader from '@/components/AppHeader';
import FieldFooter from '@/components/FieldFooter';
import { useApp } from '@/lib/AppContext';
import {
    ParkRecord,
    findNearestPark,
    getEncounterTierBadgeClass,
    formatLocationStamp,
} from '@/lib/ecosystems';
import { speciesThumbUrl, speciesSilhouetteUrl, speciesIconUrl } from '@/lib/species';
import { supabase } from '@/lib/supabase';

const SAMPLE_SPOT = {
    lat: 35.6118,
    lng: -83.4895,
    label: 'Great Smoky Mountains NP, TN',
};

function getTimeContext(date: Date) {
    const m = date.getMonth(); // 0..11
    const h = date.getHours();

    const season =
        m >= 2 && m <= 4
            ? 'Spring'
            : m >= 5 && m <= 7
            ? 'Summer'
            : m >= 8 && m <= 10
            ? 'Autumn'
            : 'Winter';

    const windowLabel =
        h >= 5 && h < 8
            ? 'Dawn'
            : h >= 8 && h < 12
            ? 'Morning'
            : h >= 12 && h < 17
            ? 'Afternoon'
            : h >= 17 && h < 20
            ? 'Dusk'
            : 'Night';

    const activeWindow =
        h >= 5 && h < 8
            ? 'Crepuscular'
            : h >= 8 && h < 17
            ? 'Diurnal'
            : h >= 17 && h < 20
            ? 'Crepuscular'
            : 'Nocturnal';

    return { season, windowLabel, activeWindow, month: m + 1 };
}

function getSeasonalDispatch(season: string) {
    if (season === 'Spring') {
        return {
            title: 'Spring Migration & Wet-Trail Watch',
            prompt:
                'Warm rain and leaf-out bring amphibians to vernal pools and songbirds back to forest edges.',
            species: [
                'Spotted Salamander',
                'Northern Cardinal',
                'Great Blue Heron',
                'Eastern Newt',
                'Painted Turtle',
            ],
        };
    }
    if (season === 'Summer') {
        return {
            title: 'Summer Canopy & Shoreline Push',
            prompt:
                'Early mornings and cool dusk hours are prime for high-country mammals and river predators.',
            species: [
                'American Black Bear',
                'Osprey',
                'North American River Otter',
                'Red-tailed Hawk',
                'Eastern Chipmunk',
            ],
        };
    }
    if (season === 'Autumn') {
        return {
            title: 'Autumn Harvest & Pre-Winter Foragers',
            prompt:
                'Animals actively bulk up across meadows and oak ridges before winter arrives.',
            species: [
                'White-tailed Deer',
                'Elk',
                'Eastern Gray Squirrel',
                'North American Beaver',
                'Red Fox',
            ],
        };
    }
    return {
        title: 'Winter Tracks & Quiet Pines Watch',
        prompt:
            'Bare trees make raptors, hardy residents, and winter visitors easier to spot along open trails.',
        species: [
            'Bald Eagle',
            'Coyote',
            'Snowy Owl',
            'Canada Goose',
            'Gray Wolf',
        ],
    };
}

export default function TrailheadHomePage() {
    const {
        user,
        isDemoUser,
        allSpecies,
        anidex,
        isUnlocked,
        getStaticInfo,
        location,
        setLocation,
    } = useApp();

    const [parks, setParks] = useState<ParkRecord[]>([]);
    const [nearbySpecies, setNearbySpecies] = useState<
        Array<{ name: string; count: number; rare_location?: boolean }>
    >([]);
    const [nearbyLoading, setNearbyLoading] = useState(true);
    const [campfireFeed, setCampfireFeed] = useState<
        Array<{
            id: string;
            species: string;
            username: string;
            avatarPika: string;
            imageUrl?: string;
            stamp: string;
            observedAt: string;
        }>
    >([]);

    const { season, windowLabel, activeWindow, month } = useMemo(
        () => getTimeContext(new Date()),
        []
    );
    const dispatch = useMemo(() => getSeasonalDispatch(season), [season]);

    const activeCoord = location || SAMPLE_SPOT;
    const usingSampleSpot = !location;

    useEffect(() => {
        fetch('/parks.json')
            .then((r) => r.json())
            .then((data: ParkRecord[]) => setParks(data))
            .catch(() => {});
    }, []);

    // Load GeoAtlas active wildlife around current coordinate & month
    useEffect(() => {
        let cancelled = false;
        setNearbyLoading(true);
        const API_BASE =
            process.env.NEXT_PUBLIC_API_URL || 'http://127.0.0.1:8000';
        fetch(
            `${API_BASE}/parks/checklist?lat=${activeCoord.lat}&lng=${activeCoord.lng}&month=${month}`
        )
            .then((r) => r.json())
            .then((data) => {
                if (cancelled) return;
                setNearbySpecies(data.species || []);
                setNearbyLoading(false);
            })
            .catch(() => {
                if (!cancelled) {
                    setNearbySpecies([]);
                    setNearbyLoading(false);
                }
            });
        return () => {
            cancelled = true;
        };
    }, [activeCoord.lat, activeCoord.lng, month]);

    // Load Campfire Pulse recent public sightings (or Demo Campfire reel)
    useEffect(() => {
        let cancelled = false;
        if (isDemoUser) {
            setCampfireFeed([
                {
                    id: 'pulse-1',
                    species: 'American Black Bear',
                    username: 'trail_maya',
                    avatarPika: 'pika-face-excited.png',
                    imageUrl: speciesIconUrl('American Black Bear'),
                    stamp: 'Great Smoky Mountains NP, TN',
                    observedAt: new Date(Date.now() - 2 * 86400_000).toISOString(),
                },
                {
                    id: 'pulse-2',
                    species: 'Wolverine',
                    username: 'alpine_leo',
                    avatarPika: 'pika-face-curious.png',
                    imageUrl: speciesIconUrl('Wolverine'),
                    stamp: 'Glacier NP, MT',
                    observedAt: new Date(Date.now() - 5 * 86400_000).toISOString(),
                },
                {
                    id: 'pulse-3',
                    species: 'American Flamingo',
                    username: 'pika_sam',
                    avatarPika: 'pika-face-friendly.png',
                    imageUrl: speciesIconUrl('American Flamingo'),
                    stamp: 'Everglades NP, FL',
                    observedAt: new Date(Date.now() - 8 * 86400_000).toISOString(),
                },
                {
                    id: 'pulse-4',
                    species: 'Moose',
                    username: 'trail_maya',
                    avatarPika: 'pika-face-excited.png',
                    imageUrl: speciesIconUrl('Moose'),
                    stamp: 'Grand Teton NP, WY',
                    observedAt: new Date(Date.now() - 12 * 86400_000).toISOString(),
                },
            ]);
            return;
        }

        async function loadCampfire() {
            try {
                const { data: obsRows } = await supabase
                    .from('observations')
                    .select('id, user_id, species, image_url, latitude, longitude, observed_at, created_at')
                    .order('created_at', { ascending: false })
                    .limit(4);
                if (!obsRows || cancelled) return;

                const uids = Array.from(
                    new Set(obsRows.map((r: any) => r.user_id).filter(Boolean))
                );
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
                    setCampfireFeed(
                        obsRows.map((o: any) => {
                            const prof = pMap.get(o.user_id);
                            return {
                                id: o.id,
                                species: o.species,
                                username:
                                    prof?.username ||
                                    `ranger_${String(o.user_id || '').slice(0, 5)}`,
                                avatarPika: prof?.avatar_pika || 'pika-face-friendly.png',
                                imageUrl: o.image_url,
                                stamp: formatLocationStamp(
                                    o.latitude,
                                    o.longitude,
                                    parks
                                ),
                                observedAt: o.observed_at || o.created_at,
                            };
                        })
                    );
                }
            } catch {}
        }

        loadCampfire();
        return () => {
            cancelled = true;
        };
    }, [isDemoUser, parks]);

    const nearestPark = useMemo(() => {
        if (!parks.length) return null;
        return findNearestPark(activeCoord.lat, activeCoord.lng, parks, 400);
    }, [parks, activeCoord.lat, activeCoord.lng]);

    // Prioritize un-inked active species matching current activity window
    const featuredNearby = useMemo(() => {
        const enriched = nearbySpecies
            .map((item) => {
                const info = getStaticInfo(item.name);
                if (!info) return null;
                const uninked = !isUnlocked(item.name);
                const matchesWindow =
                    (info.activity_window || '').toLowerCase() ===
                    activeWindow.toLowerCase();
                return {
                    ...item,
                    info,
                    uninked,
                    matchesWindow,
                };
            })
            .filter((x): x is NonNullable<typeof x> => Boolean(x));

        return enriched
            .sort((a, b) => {
                if (a.uninked !== b.uninked) return a.uninked ? -1 : 1;
                if (a.matchesWindow !== b.matchesWindow) return a.matchesWindow ? -1 : 1;
                return b.count - a.count;
            })
            .slice(0, 6);
    }, [nearbySpecies, allSpecies, anidex, activeWindow]);

    const unlockedCount = useMemo(
        () => allSpecies.filter((s) => isUnlocked(s.name)).length,
        [allSpecies, anidex]
    );

    const dispatchStampedCount = dispatch.species.filter((n) =>
        isUnlocked(n)
    ).length;

    const handleRequestGps = () => {
        if (typeof navigator !== 'undefined' && navigator.geolocation) {
            navigator.geolocation.getCurrentPosition(
                (pos) =>
                    setLocation({
                        lat: pos.coords.latitude,
                        lng: pos.coords.longitude,
                    }),
                () => {}
            );
        }
    };

    return (
        <main className="min-h-screen bg-[#EAE3D2] text-[#162A20] pb-24 md:pb-8 flex flex-col">
            <WelcomeOverlay />
            <AppHeader />

            <div className="max-w-6xl mx-auto w-full px-4 sm:px-6 pt-6 space-y-6 flex-1">
                {/* 1. TRAILHEAD HERO BRIEFING */}
                <section className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow-lg p-6 sm:p-8">
                    <div className="flex flex-col md:flex-row md:items-center justify-between gap-6">
                        <div className="flex items-start sm:items-center gap-4">
                            <img
                                src="/mascot/pika-scouting.png"
                                alt="Trailhead Pika Scout"
                                className="w-20 h-20 sm:w-24 sm:h-24 object-contain shrink-0"
                            />
                            <div className="space-y-1.5">
                                <div className="flex flex-wrap items-center gap-2">
                                    <span className="px-2.5 py-0.5 rounded-full bg-[#162A20] text-[#F4DE9B] font-mono-tech text-[10px] font-extrabold uppercase tracking-widest inline-flex items-center gap-1">
                                        <Compass size={11} />
                                        <span>
                                            {season} · {windowLabel} Trailhead
                                        </span>
                                    </span>
                                    {user && (
                                        <span className="font-mono-tech text-[11px] font-extrabold text-[#234733]">
                                            {unlockedCount} Species Inked
                                        </span>
                                    )}
                                </div>
                                <h1 className="font-editorial text-3xl sm:text-5xl text-[#162A20] leading-none">
                                    Step Outside. Spot What&apos;s Moving.
                                </h1>
                                <p className="text-xs sm:text-sm text-[#5A655E] font-medium max-w-xl">
                                    See wildlife peaking around your trails right now, stamp
                                    Polaroids with OOGWAY vision, and build your personal field
                                    journal.
                                </p>
                            </div>
                        </div>

                        <div className="flex flex-col sm:flex-row md:flex-col gap-2.5 shrink-0">
                            <Link
                                href="/spot"
                                className="tactile-btn px-6 py-3.5 rounded-full bg-[#C84B31] hover:bg-[#b23f27] text-[#FBF8F1] font-extrabold text-xs uppercase tracking-widest flex items-center justify-center gap-2"
                            >
                                <Camera size={16} />
                                <span>Spot / Upload Photo →</span>
                            </Link>
                            <div className="flex items-center gap-2">
                                <Link
                                    href="/anidex"
                                    className="flex-1 tactile-btn px-4 py-2 rounded-full bg-[#F7F3E8] hover:bg-[#F4DE9B] text-[#162A20] font-extrabold text-[11px] uppercase tracking-wider flex items-center justify-center gap-1.5"
                                >
                                    <BookOpen size={13} />
                                    <span>AniDex</span>
                                </Link>
                                {usingSampleSpot && (
                                    <button
                                        type="button"
                                        onClick={handleRequestGps}
                                        className="tactile-btn px-4 py-2 rounded-full bg-[#E8B84B] text-[#162A20] font-extrabold text-[11px] uppercase tracking-wider flex items-center justify-center gap-1 cursor-pointer"
                                    >
                                        <MapPin size={12} />
                                        <span>Use GPS</span>
                                    </button>
                                )}
                            </div>
                        </div>
                    </div>
                </section>

                {/* 2. ACTIVE AROUND YOU RIGHT NOW */}
                <section className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2 border-b-2 border-[#162A20]/15 pb-3">
                        <div>
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1.5">
                                <Sparkles size={12} />
                                <span>
                                    ACTIVE NOW ({activeWindow.toUpperCase()}) ·{' '}
                                    {usingSampleSpot ? SAMPLE_SPOT.label : 'YOUR AREA'}
                                </span>
                            </span>
                            <h2 className="font-editorial text-2xl sm:text-3xl text-[#162A20] leading-none mt-1">
                                Targets Peaking This Month
                            </h2>
                        </div>

                        <Link
                            href="/map"
                            className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#234733] hover:text-[#C84B31] flex items-center gap-1"
                        >
                            <span>Full Park Checklist</span>
                            <ArrowRight size={13} />
                        </Link>
                    </div>

                    {nearbyLoading ? (
                        <div className="py-8 text-center font-mono-tech text-xs font-bold text-[#5A655E]">
                            Scanning local GeoAtlas wildlife grids...
                        </div>
                    ) : featuredNearby.length > 0 ? (
                        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
                            {featuredNearby.map((item) => (
                                <Link
                                    key={item.name}
                                    href={`/anidex?species=${encodeURIComponent(item.name)}`}
                                    className={`group rounded-2xl border-2 border-[#162A20] p-3 flex flex-col justify-between gap-2 transition-all hover:-translate-y-0.5 ${
                                        item.uninked
                                            ? 'bg-[#F7F3E8] hover:bg-[#F4DE9B]/40'
                                            : 'bg-[#F4DE9B]/35'
                                    }`}
                                >
                                    <div className="flex items-center justify-between gap-1">
                                        <span
                                            className={`px-1.5 py-0.5 rounded-full border font-mono-tech text-[8px] font-extrabold uppercase ${getEncounterTierBadgeClass(
                                                item.info.encounter_tier
                                            )}`}
                                        >
                                            {item.info.encounter_tier || 'Abundant'}
                                        </span>
                                        <span
                                            className={`px-1.5 py-0.5 rounded font-mono-tech text-[8px] font-extrabold uppercase ${
                                                item.uninked
                                                    ? 'bg-[#EAE3D2] text-[#162A20]'
                                                    : 'bg-[#C84B31] text-[#FBF8F1]'
                                            }`}
                                        >
                                            {item.uninked ? 'UN-INKED' : 'INKED'}
                                        </span>
                                    </div>

                                    <div className="h-20 flex items-center justify-center p-1">
                                        <img
                                            src={
                                                item.uninked
                                                    ? speciesSilhouetteUrl(item.name)
                                                    : speciesThumbUrl(item.name)
                                            }
                                            alt={item.name}
                                            className="w-[85%] h-[85%] object-contain group-hover:scale-105 transition-transform"
                                        />
                                    </div>

                                    <div>
                                        <p className="font-extrabold text-xs text-[#162A20] truncate leading-tight">
                                            {item.name}
                                        </p>
                                        <p className="font-mono-tech text-[9px] font-bold text-[#5A655E] mt-0.5">
                                            {item.count} logged ·{' '}
                                            {item.matchesWindow ? (
                                                <span className="text-[#C84B31]">Active Now</span>
                                            ) : (
                                                item.info.zone || item.info.activity_window
                                            )}
                                        </p>
                                    </div>
                                </Link>
                            ))}
                        </div>
                    ) : (
                        <p className="text-xs text-[#5A655E] py-4">
                            Connect to the GeoAtlas API to preview species active near your location.
                        </p>
                    )}
                </section>

                {/* 3. WEEKEND PARK SPOTLIGHT & SEASONAL FIELD DISPATCH */}
                <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    {/* Weekend Park Spotlight */}
                    <div className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 flex flex-col justify-between gap-4">
                        <div className="space-y-2">
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#234733] flex items-center gap-1.5">
                                <MapPin size={12} />
                                <span>WEEKEND PARK SPOTLIGHT</span>
                            </span>
                            <h2 className="font-editorial text-2xl sm:text-3xl text-[#162A20] leading-none">
                                {nearestPark
                                    ? nearestPark.park.name
                                    : SAMPLE_SPOT.label}
                            </h2>
                            <p className="text-xs text-[#5A655E] font-medium">
                                {nearestPark
                                    ? `${nearestPark.park.state}, ${nearestPark.park.country} · ~${Math.round(
                                          nearestPark.distKm * 0.621371
                                      )} miles from ${usingSampleSpot ? 'sample pin' : 'you'} · ${
                                          nearbySpecies.length
                                      } species active nearby this month.`
                                    : 'Load parks atlas to spotlight your closest National or State Park.'}
                            </p>
                        </div>

                        <div className="flex flex-wrap gap-2">
                            <Link
                                href={`/map?park=${encodeURIComponent(
                                    nearestPark?.park.name || 'Great Smoky Mountains NP'
                                )}`}
                                className="tactile-btn px-4 py-2.5 rounded-full bg-[#234733] text-[#F4DE9B] font-extrabold text-xs uppercase tracking-wider inline-flex items-center gap-1.5"
                            >
                                <span>Open Park Guestbook &amp; Checklist →</span>
                            </Link>
                        </div>
                    </div>

                    {/* Seasonal Field Dispatch */}
                    <div className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 flex flex-col justify-between gap-4">
                        <div className="space-y-2">
                            <div className="flex items-center justify-between gap-2">
                                <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1.5">
                                    <Calendar size={12} />
                                    <span>SEASONAL FIELD DISPATCH</span>
                                </span>
                                <span className="px-2.5 py-0.5 rounded-full bg-[#F4DE9B] border border-[#162A20] font-mono-tech text-[10px] font-extrabold text-[#162A20]">
                                    {dispatchStampedCount}/5 Stamped
                                </span>
                            </div>
                            <h2 className="font-editorial text-2xl sm:text-3xl text-[#162A20] leading-none">
                                {dispatch.title}
                            </h2>
                            <p className="text-xs text-[#5A655E] font-medium">
                                {dispatch.prompt}
                            </p>
                        </div>

                        <div className="flex flex-wrap gap-1.5">
                            {dispatch.species.map((spName) => {
                                const done = isUnlocked(spName);
                                return (
                                    <Link
                                        key={spName}
                                        href={`/anidex?species=${encodeURIComponent(spName)}`}
                                        className={`px-3 py-1 rounded-full border font-mono-tech text-[10px] font-extrabold inline-flex items-center gap-1 transition-colors ${
                                            done
                                                ? 'bg-[#234733] text-[#F4DE9B] border-[#162A20]'
                                                : 'bg-[#F7F3E8] hover:bg-[#F4DE9B] text-[#162A20] border-[#162A20]'
                                        }`}
                                    >
                                        {done && <CheckCircle size={10} />}
                                        <span>{spName}</span>
                                    </Link>
                                );
                            })}
                        </div>
                    </div>
                </section>

                {/* 4. CAMPFIRE PULSE (LATEST FIELD LOGS) */}
                <section className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 space-y-4">
                    <div className="flex items-center justify-between gap-2 border-b-2 border-[#162A20]/15 pb-3">
                        <div>
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1.5">
                                <Users size={12} />
                                <span>CAMPFIRE PULSE</span>
                            </span>
                            <h2 className="font-editorial text-2xl sm:text-3xl text-[#162A20] leading-none mt-1">
                                Latest Polaroids From the Trail
                            </h2>
                        </div>
                        <Link
                            href="/anidex"
                            className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#C84B31] hover:underline"
                        >
                            Explore Deck →
                        </Link>
                    </div>

                    {campfireFeed.length > 0 ? (
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
                            {campfireFeed.map((item) => (
                                <Link
                                    key={item.id}
                                    href={`/anidex?species=${encodeURIComponent(item.species)}`}
                                    className="bg-[#F7F3E8] hover:bg-[#F4DE9B]/45 p-3 rounded-2xl border-2 border-[#162A20] tactile-shadow-sm flex flex-col gap-2 transition-all hover:-translate-y-0.5"
                                >
                                    <div className="flex items-center gap-2">
                                        <img
                                            src={`/mascot/${item.avatarPika}`}
                                            alt={item.username}
                                            className="w-7 h-7 rounded-full bg-[#F4DE9B] border border-[#162A20] p-0.5 object-contain shrink-0"
                                        />
                                        <span className="font-mono-tech text-[11px] font-extrabold text-[#162A20] truncate">
                                            @{item.username}
                                        </span>
                                    </div>
                                    <div className="h-32 rounded-xl border border-[#162A20] bg-[#EAE3D2] overflow-hidden">
                                        <img
                                            src={item.imageUrl || speciesIconUrl(item.species)}
                                            alt={item.species}
                                            className="w-full h-full object-cover"
                                        />
                                    </div>
                                    <div>
                                        <p className="font-extrabold text-sm text-[#162A20] truncate">
                                            {item.species}
                                        </p>
                                        <p className="font-mono-tech text-[10px] font-bold text-[#C84B31] truncate">
                                            {item.stamp}
                                        </p>
                                    </div>
                                </Link>
                            ))}
                        </div>
                    ) : (
                        <div className="bg-[#F7F3E8] rounded-2xl border-2 border-dashed border-[#162A20]/30 p-6 text-center space-y-2">
                            <p className="font-editorial text-xl text-[#162A20]">
                                No Public Campfire Polaroids Yet
                            </p>
                            <p className="text-xs text-[#5A655E]">
                                Spot an animal on `/spot` or preview locally with `?demo=1` to see
                                community cards here.
                            </p>
                        </div>
                    )}
                </section>
            </div>

            <FieldFooter />
        </main>
    );
}
