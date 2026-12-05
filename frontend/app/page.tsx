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
    Film,
    Award,
    Moon,
    Eye,
    ThumbsUp,
    Flame,
} from 'lucide-react';
import WelcomeOverlay from '@/components/WelcomeOverlay';
import AppHeader from '@/components/AppHeader';
import FieldFooter from '@/components/FieldFooter';
import { useApp, SpeciesInfo } from '@/lib/AppContext';
import {
    ParkRecord,
    findNearestPark,
    getEncounterTierBadgeClass,
    formatLocationStamp,
    haversineKm,
    speciesMatchesPlace,
} from '@/lib/ecosystems';
import { speciesThumbUrl, speciesSilhouetteUrl, speciesIconUrl } from '@/lib/species';
import { listTrailRoll } from '@/lib/trailRoll';
import { supabase } from '@/lib/supabase';

const SAMPLE_SPOT = {
    lat: 35.6118,
    lng: -83.4895,
    label: 'Great Smoky Mountains NP, TN',
};

const DEMO_SOCIAL_KEY = 'rustle_demo_social_v1';
const DEMO_FRIEND_USERNAMES = new Set(['trail_maya', 'alpine_leo']);

type TrailheadReaction = 'great_shot' | 'rare_find';

interface CampfireCardItem {
    id: string;
    userId: string;
    species: string;
    username: string;
    avatarPika: string;
    imageUrl?: string;
    stamp: string;
    observedAt: string;
    isFriend: boolean;
    confirmCount: number;
    confirmedByMe: boolean;
    greatShotCount: number;
    greatShotByMe: boolean;
    rareFindCount: number;
    rareFindByMe: boolean;
    isDemo?: boolean;
}

interface DemoSocialStore {
    confirms: Record<string, boolean>;
    reactions: Record<string, Record<string, boolean>>;
}

function readDemoSocial(): DemoSocialStore {
    try {
        const raw = localStorage.getItem(DEMO_SOCIAL_KEY);
        if (raw) return JSON.parse(raw);
    } catch {}
    return { confirms: {}, reactions: {} };
}

function writeDemoSocial(store: DemoSocialStore) {
    try {
        localStorage.setItem(DEMO_SOCIAL_KEY, JSON.stringify(store));
    } catch {}
}

function hashDateSeed(dateKey: string): number {
    let h = 2166136261;
    for (let i = 0; i < dateKey.length; i++) {
        h ^= dateKey.charCodeAt(i);
        h = Math.imul(h, 16777619);
    }
    return Math.abs(h);
}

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
    const [trailRollCount, setTrailRollCount] = useState(0);
    const [campfireFeed, setCampfireFeed] = useState<CampfireCardItem[]>([]);
    const [campfireFilter, setCampfireFilter] = useState<'all' | 'friends'>('all');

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

        listTrailRoll()
            .then((items) => setTrailRollCount(items.length))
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

    // Load interactive Campfire Social Pulse (Friends vs All Rangers)
    useEffect(() => {
        let cancelled = false;

        if (isDemoUser) {
            const store = readDemoSocial();
            const seeds = [
                {
                    id: 'pulse-1',
                    userId: 'demo-friend-maya',
                    species: 'American Black Bear',
                    username: 'trail_maya',
                    avatarPika: 'pika-face-excited.png',
                    stamp: 'Great Smoky Mountains NP, TN',
                    daysAgo: 2,
                    baseConfirm: 4,
                    baseGreatShot: 3,
                    baseRare: 1,
                },
                {
                    id: 'pulse-2',
                    userId: 'demo-friend-leo',
                    species: 'Wolverine',
                    username: 'alpine_leo',
                    avatarPika: 'pika-face-curious.png',
                    stamp: 'Glacier NP, MT',
                    daysAgo: 5,
                    baseConfirm: 6,
                    baseGreatShot: 2,
                    baseRare: 4,
                },
                {
                    id: 'pulse-3',
                    userId: 'demo-ranger-sam',
                    species: 'American Flamingo',
                    username: 'pika_sam',
                    avatarPika: 'pika-face-friendly.png',
                    stamp: 'Everglades NP, FL',
                    daysAgo: 8,
                    baseConfirm: 5,
                    baseGreatShot: 4,
                    baseRare: 3,
                },
                {
                    id: 'pulse-4',
                    userId: 'demo-friend-maya',
                    species: 'Moose',
                    username: 'trail_maya',
                    avatarPika: 'pika-face-excited.png',
                    stamp: 'Grand Teton NP, WY',
                    daysAgo: 12,
                    baseConfirm: 3,
                    baseGreatShot: 2,
                    baseRare: 1,
                },
            ];

            setCampfireFeed(
                seeds.map((s) => {
                    const myConfirm = Boolean(store.confirms[s.id]);
                    const myReacts = store.reactions[s.id] || {};
                    const gs = Boolean(myReacts.great_shot);
                    const rf = Boolean(myReacts.rare_find);
                    return {
                        id: s.id,
                        userId: s.userId,
                        species: s.species,
                        username: s.username,
                        avatarPika: s.avatarPika,
                        imageUrl: speciesIconUrl(s.species),
                        stamp: s.stamp,
                        observedAt: new Date(
                            Date.now() - s.daysAgo * 86400_000
                        ).toISOString(),
                        isFriend: DEMO_FRIEND_USERNAMES.has(s.username),
                        confirmCount: s.baseConfirm + (myConfirm ? 1 : 0),
                        confirmedByMe: myConfirm,
                        greatShotCount: s.baseGreatShot + (gs ? 1 : 0),
                        greatShotByMe: gs,
                        rareFindCount: s.baseRare + (rf ? 1 : 0),
                        rareFindByMe: rf,
                        isDemo: true,
                    };
                })
            );
            return;
        }

        async function loadCampfire() {
            try {
                const friendIds = new Set<string>();
                if (user) {
                    const { data: fRows } = await supabase
                        .from('friendships')
                        .select('requester_id, addressee_id, status')
                        .eq('status', 'accepted')
                        .or(`requester_id.eq.${user.id},addressee_id.eq.${user.id}`);
                    for (const row of fRows || []) {
                        friendIds.add(
                            row.requester_id === user.id
                                ? row.addressee_id
                                : row.requester_id
                        );
                    }
                }

                const { data: obsRows } = await supabase
                    .from('observations')
                    .select(
                        'id, user_id, species, image_url, latitude, longitude, observed_at, created_at'
                    )
                    .order('created_at', { ascending: false })
                    .limit(8);
                if (!obsRows || cancelled) return;

                const obsIds = obsRows.map((r: any) => r.id);
                const uids = Array.from(
                    new Set(obsRows.map((r: any) => r.user_id).filter(Boolean))
                );

                const [profsRes, confirmsRes, reactsRes] = await Promise.all([
                    uids.length > 0
                        ? supabase
                              .from('profiles')
                              .select('id, username, avatar_pika')
                              .in('id', uids)
                        : Promise.resolve({ data: [] as any[] }),
                    obsIds.length > 0
                        ? supabase
                              .from('observation_confirms')
                              .select('observation_id, user_id')
                              .in('observation_id', obsIds)
                        : Promise.resolve({ data: [] as any[] }),
                    obsIds.length > 0
                        ? supabase
                              .from('observation_reactions')
                              .select('observation_id, user_id, stamp_type')
                              .in('observation_id', obsIds)
                        : Promise.resolve({ data: [] as any[] }),
                ]);

                const pMap = new Map<string, any>();
                for (const p of profsRes.data || []) pMap.set(p.id, p);

                const confirmCounts = new Map<string, number>();
                const myConfirms = new Set<string>();
                for (const c of confirmsRes.data || []) {
                    confirmCounts.set(
                        c.observation_id,
                        (confirmCounts.get(c.observation_id) || 0) + 1
                    );
                    if (user && c.user_id === user.id) {
                        myConfirms.add(c.observation_id);
                    }
                }

                const gsCounts = new Map<string, number>();
                const myGs = new Set<string>();
                const rfCounts = new Map<string, number>();
                const myRf = new Set<string>();
                for (const r of reactsRes.data || []) {
                    if (r.stamp_type === 'great_shot') {
                        gsCounts.set(
                            r.observation_id,
                            (gsCounts.get(r.observation_id) || 0) + 1
                        );
                        if (user && r.user_id === user.id) myGs.add(r.observation_id);
                    } else if (r.stamp_type === 'rare_find') {
                        rfCounts.set(
                            r.observation_id,
                            (rfCounts.get(r.observation_id) || 0) + 1
                        );
                        if (user && r.user_id === user.id) myRf.add(r.observation_id);
                    }
                }

                if (!cancelled) {
                    setCampfireFeed(
                        obsRows.map((o: any) => {
                            const prof = pMap.get(o.user_id);
                            return {
                                id: o.id,
                                userId: o.user_id,
                                species: o.species,
                                username:
                                    prof?.username ||
                                    `ranger_${String(o.user_id || '').slice(0, 5)}`,
                                avatarPika:
                                    prof?.avatar_pika || 'pika-face-friendly.png',
                                imageUrl: o.image_url,
                                stamp: formatLocationStamp(
                                    o.latitude,
                                    o.longitude,
                                    parks
                                ),
                                observedAt: o.observed_at || o.created_at,
                                isFriend: Boolean(user && friendIds.has(o.user_id)),
                                confirmCount: confirmCounts.get(o.id) || 0,
                                confirmedByMe: myConfirms.has(o.id),
                                greatShotCount: gsCounts.get(o.id) || 0,
                                greatShotByMe: myGs.has(o.id),
                                rareFindCount: rfCounts.get(o.id) || 0,
                                rareFindByMe: myRf.has(o.id),
                                isDemo: false,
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
    }, [isDemoUser, user, parks]);

    const handleToggleConfirm = async (item: CampfireCardItem) => {
        const nextVal = !item.confirmedByMe;
        setCampfireFeed((prev) =>
            prev.map((row) =>
                row.id === item.id
                    ? {
                          ...row,
                          confirmedByMe: nextVal,
                          confirmCount: Math.max(
                              0,
                              row.confirmCount + (nextVal ? 1 : -1)
                          ),
                      }
                    : row
            )
        );

        if (item.isDemo) {
            const store = readDemoSocial();
            store.confirms[item.id] = nextVal;
            writeDemoSocial(store);
            return;
        }
        if (!user) return;
        try {
            if (nextVal) {
                await supabase.from('observation_confirms').insert({
                    observation_id: item.id,
                    user_id: user.id,
                });
            } else {
                await supabase
                    .from('observation_confirms')
                    .delete()
                    .eq('observation_id', item.id)
                    .eq('user_id', user.id);
            }
        } catch {}
    };

    const handleToggleReaction = async (
        item: CampfireCardItem,
        stamp: TrailheadReaction
    ) => {
        const currentVal =
            stamp === 'great_shot' ? item.greatShotByMe : item.rareFindByMe;
        const nextVal = !currentVal;

        setCampfireFeed((prev) =>
            prev.map((row) => {
                if (row.id !== item.id) return row;
                if (stamp === 'great_shot') {
                    return {
                        ...row,
                        greatShotByMe: nextVal,
                        greatShotCount: Math.max(
                            0,
                            row.greatShotCount + (nextVal ? 1 : -1)
                        ),
                    };
                }
                return {
                    ...row,
                    rareFindByMe: nextVal,
                    rareFindCount: Math.max(
                        0,
                        row.rareFindCount + (nextVal ? 1 : -1)
                    ),
                };
            })
        );

        if (item.isDemo) {
            const store = readDemoSocial();
            const existing = store.reactions[item.id] || {};
            existing[stamp] = nextVal;
            store.reactions[item.id] = existing;
            writeDemoSocial(store);
            return;
        }
        if (!user) return;
        try {
            if (nextVal) {
                await supabase.from('observation_reactions').insert({
                    observation_id: item.id,
                    user_id: user.id,
                    stamp_type: stamp,
                });
            } else {
                await supabase
                    .from('observation_reactions')
                    .delete()
                    .eq('observation_id', item.id)
                    .eq('user_id', user.id)
                    .eq('stamp_type', stamp);
            }
        } catch {}
    };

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
                if (a.matchesWindow !== b.matchesWindow)
                    return a.matchesWindow ? -1 : 1;
                return b.count - a.count;
            })
            .slice(0, 6);
    }, [nearbySpecies, allSpecies, anidex, activeWindow]);

    const unlockedCount = useMemo(
        () => allSpecies.filter((s) => isUnlocked(s.name)).length,
        [allSpecies, anidex]
    );

    // Challenge 1: Seasonal Dispatch
    const dispatchStampedCount = dispatch.species.filter((n) =>
        isUnlocked(n)
    ).length;

    // Challenge 2: Trail Explorer (3 Distinct Parks)
    const stampedParks = useMemo(() => {
        if (!parks.length || !anidex.length) return [] as string[];
        const seen = new Set<string>();
        for (const obs of anidex) {
            if (obs.lat !== undefined && obs.lng !== undefined) {
                const match = findNearestPark(obs.lat, obs.lng, parks, 150);
                if (match) seen.add(match.park.name);
            }
        }
        return Array.from(seen);
    }, [anidex, parks]);

    // Challenge 3: Night & Rare Watch (1 Elusive+ OR 1 Nocturnal/Crepuscular species)
    const nightOrRareInked = useMemo(() => {
        const rareTiers = new Set(['Elusive', 'Scarce', 'Wonder', 'Anomaly']);
        return allSpecies.filter((s) => {
            if (!isUnlocked(s.name)) return false;
            const tierMatch = rareTiers.has(s.encounter_tier || '');
            const windowMatch =
                s.activity_window === 'Nocturnal' ||
                s.activity_window === 'Crepuscular';
            return tierMatch || windowMatch;
        });
    }, [allSpecies, anidex]);

    // Daily Specimen Spotlight ("Field Fact of the Day")
    const dailySpotlight: SpeciesInfo | null = useMemo(() => {
        if (!allSpecies.length) return null;
        const now = new Date();
        const key = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(
            2,
            '0'
        )}-${String(now.getDate()).padStart(2, '0')}`;
        const idx = hashDateSeed(key) % allSpecies.length;
        return allSpecies[idx] || allSpecies[0];
    }, [allSpecies]);

    // Closest Un-Inked Bucket-List Radar (Wonder -> Scarce fallback)
    const wonderRadar = useMemo(() => {
        if (!allSpecies.length) return null;
        const uninkedWonders = allSpecies.filter(
            (s) => s.encounter_tier === 'Wonder' && !isUnlocked(s.name)
        );
        const pool =
            uninkedWonders.length > 0
                ? uninkedWonders
                : allSpecies.filter(
                      (s) => s.encounter_tier === 'Scarce' && !isUnlocked(s.name)
                  );
        if (!pool.length) return null;

        let best: {
            species: SpeciesInfo;
            park: ParkRecord | null;
            miles: number | null;
            hotspotLabel: string;
        } | null = null;

        for (const sp of pool) {
            if (parks.length > 0) {
                let bestParkForSp: ParkRecord | null = null;
                let bestDistKm = Infinity;
                for (const p of parks) {
                    if (speciesMatchesPlace(sp, p.name, p.state)) {
                        const d = haversineKm(
                            activeCoord.lat,
                            activeCoord.lng,
                            p.lat,
                            p.lng
                        );
                        if (d < bestDistKm) {
                            bestDistKm = d;
                            bestParkForSp = p;
                        }
                    }
                }
                if (bestParkForSp) {
                    const miles = Math.round(bestDistKm * 0.621371);
                    if (!best || best.miles === null || miles < best.miles) {
                        best = {
                            species: sp,
                            park: bestParkForSp,
                            miles,
                            hotspotLabel: `${bestParkForSp.name}, ${bestParkForSp.state}`,
                        };
                    }
                }
            }
        }

        if (!best) {
            const fallback = pool[0];
            best = {
                species: fallback,
                park: null,
                miles: null,
                hotspotLabel:
                    fallback.hotspots?.[0] || 'North American Flagship Refuges',
            };
        }
        return best;
    }, [allSpecies, anidex, parks, activeCoord.lat, activeCoord.lng]);

    const visibleCampfireFeed = useMemo(() => {
        const list =
            campfireFilter === 'friends'
                ? campfireFeed.filter((item) => item.isFriend)
                : campfireFeed;
        return list.slice(0, 4);
    }, [campfireFeed, campfireFilter]);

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
        <main className="min-h-screen bg-[#EAE3D2] text-[#162A20] pb-28 md:pb-8 flex flex-col">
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

                {/* OFFLINE TRAIL FILM ROLL QUEUE BANNER */}
                {trailRollCount > 0 && (
                    <Link
                        href="/spot"
                        className="block bg-[#E8B84B] hover:bg-[#F4DE9B] rounded-2xl border-2 border-[#162A20] tactile-shadow-sm px-5 py-3.5 transition-colors"
                    >
                        <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-3">
                                <span className="w-8 h-8 rounded-lg bg-[#162A20] text-[#F4DE9B] flex items-center justify-center shrink-0">
                                    <Film size={16} />
                                </span>
                                <div>
                                    <p className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#162A20]/80">
                                        OFFLINE TRAIL FILM ROLL
                                    </p>
                                    <p className="font-extrabold text-sm text-[#162A20]">
                                        {trailRollCount} Trail Roll Photo
                                        {trailRollCount === 1 ? '' : 's'} Queued Offline —
                                        Develop With OOGWAY
                                    </p>
                                </div>
                            </div>
                            <span className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20] inline-flex items-center gap-1">
                                <span>Open Darkroom</span>
                                <ArrowRight size={14} />
                            </span>
                        </div>
                    </Link>
                )}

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
                                    href={`/anidex?species=${encodeURIComponent(
                                        item.name
                                    )}`}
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
                                                <span className="text-[#C84B31]">
                                                    Active Now
                                                </span>
                                            ) : (
                                                item.info.zone ||
                                                item.info.activity_window
                                            )}
                                        </p>
                                    </div>
                                </Link>
                            ))}
                        </div>
                    ) : (
                        <p className="text-xs text-[#5A655E] py-4">
                            Connect to the GeoAtlas API to preview species active near
                            your location.
                        </p>
                    )}
                </section>

                {/* 3. ACTIVE FIELD CHALLENGES (3-CARD STRIP) */}
                <section className="space-y-3">
                    <div className="flex items-center justify-between px-1">
                        <span className="font-mono-tech text-[11px] font-extrabold uppercase tracking-widest text-[#234733] flex items-center gap-1.5">
                            <Award size={13} />
                            <span>ACTIVE FIELD CHALLENGES</span>
                        </span>
                        <Link
                            href="/you"
                            className="font-mono-tech text-[11px] font-extrabold uppercase tracking-wider text-[#C84B31] hover:underline"
                        >
                            All Patches &amp; Sets →
                        </Link>
                    </div>

                    <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                        {/* Challenge 1: Seasonal Dispatch */}
                        <div className="bg-[#FBF8F1] rounded-2xl border-2 border-[#162A20] tactile-shadow p-5 flex flex-col justify-between gap-3.5">
                            <div className="space-y-1.5">
                                <div className="flex items-center justify-between gap-2">
                                    <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1">
                                        <Calendar size={12} />
                                        <span>SEASONAL DISPATCH</span>
                                    </span>
                                    <span className="px-2 py-0.5 rounded-full bg-[#F4DE9B] border border-[#162A20] font-mono-tech text-[10px] font-extrabold text-[#162A20]">
                                        {dispatchStampedCount}/5 Stamped
                                    </span>
                                </div>
                                <h3 className="font-editorial text-2xl text-[#162A20] leading-tight">
                                    {dispatch.title}
                                </h3>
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
                                            href={`/anidex?species=${encodeURIComponent(
                                                spName
                                            )}`}
                                            className={`px-2.5 py-1 rounded-full border font-mono-tech text-[10px] font-extrabold inline-flex items-center gap-1 transition-colors ${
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

                        {/* Challenge 2: Trail Explorer (3 Parks) */}
                        <div className="bg-[#FBF8F1] rounded-2xl border-2 border-[#162A20] tactile-shadow p-5 flex flex-col justify-between gap-3.5">
                            <div className="space-y-1.5">
                                <div className="flex items-center justify-between gap-2">
                                    <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#234733] flex items-center gap-1">
                                        <MapPin size={12} />
                                        <span>TRAIL EXPLORER</span>
                                    </span>
                                    <span
                                        className={`px-2 py-0.5 rounded-full border font-mono-tech text-[10px] font-extrabold ${
                                            stampedParks.length >= 3
                                                ? 'bg-[#234733] text-[#F4DE9B] border-[#162A20]'
                                                : 'bg-[#F4DE9B] text-[#162A20] border-[#162A20]'
                                        }`}
                                    >
                                        {Math.min(3, stampedParks.length)}/3 Parks
                                    </span>
                                </div>
                                <h3 className="font-editorial text-2xl text-[#162A20] leading-tight">
                                    Stamp 3 Distinct Parks
                                </h3>
                                <p className="text-xs text-[#5A655E] font-medium">
                                    Pin sightings across 3 separate parks or refuges on the
                                    Atlas to earn your roving passport mark.
                                </p>
                            </div>

                            <div className="space-y-2.5">
                                <div className="h-2.5 bg-[#EAE3D2] rounded-full border border-[#162A20] overflow-hidden">
                                    <div
                                        className="h-full bg-[#234733] transition-all"
                                        style={{
                                            width: `${Math.min(
                                                100,
                                                (stampedParks.length / 3) * 100
                                            )}%`,
                                        }}
                                    />
                                </div>
                                <div className="flex flex-wrap items-center justify-between gap-2">
                                    <div className="flex flex-wrap gap-1">
                                        {stampedParks.slice(0, 3).map((pk) => (
                                            <span
                                                key={pk}
                                                className="px-2 py-0.5 rounded bg-[#EAE3D2] border border-[#162A20]/30 font-mono-tech text-[9px] font-extrabold text-[#162A20] truncate max-w-[140px]"
                                            >
                                                ✓ {pk}
                                            </span>
                                        ))}
                                    </div>
                                    <Link
                                        href="/map"
                                        className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#234733] hover:text-[#C84B31]"
                                    >
                                        Open Atlas →
                                    </Link>
                                </div>
                            </div>
                        </div>

                        {/* Challenge 3: Night & Rare Watch */}
                        <div className="bg-[#FBF8F1] rounded-2xl border-2 border-[#162A20] tactile-shadow p-5 flex flex-col justify-between gap-3.5">
                            <div className="space-y-1.5">
                                <div className="flex items-center justify-between gap-2">
                                    <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1">
                                        <Moon size={12} />
                                        <span>NIGHT &amp; RARE WATCH</span>
                                    </span>
                                    <span
                                        className={`px-2 py-0.5 rounded-full border font-mono-tech text-[10px] font-extrabold ${
                                            nightOrRareInked.length >= 1
                                                ? 'bg-[#E8B84B] text-[#162A20] border-[#162A20]'
                                                : 'bg-[#F7F3E8] text-[#162A20] border-[#162A20]'
                                        }`}
                                    >
                                        {nightOrRareInked.length >= 1
                                            ? '★ Complete'
                                            : '0/1 Inked'}
                                    </span>
                                </div>
                                <h3 className="font-editorial text-2xl text-[#162A20] leading-tight">
                                    Dawn, Dusk, or Elusive Find
                                </h3>
                                <p className="text-xs text-[#5A655E] font-medium">
                                    Ink at least 1 <span className="font-bold">Elusive+</span>{' '}
                                    tier species or a <span className="font-bold">Nocturnal</span>{' '}
                                    / <span className="font-bold">Crepuscular</span> animal.
                                </p>
                            </div>

                            <div className="flex items-center justify-between gap-2 pt-1 border-t border-dashed border-[#162A20]/20">
                                <span className="font-mono-tech text-[10px] font-bold text-[#5A655E] truncate">
                                    {nightOrRareInked.length > 0
                                        ? `Stamped: ${nightOrRareInked[0].name}${
                                              nightOrRareInked.length > 1
                                                  ? ` +${nightOrRareInked.length - 1}`
                                                  : ''
                                          }`
                                        : 'Still un-inked in your deck'}
                                </span>
                                <Link
                                    href="/anidex?tier=Elusive"
                                    className="font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#C84B31] hover:underline shrink-0"
                                >
                                    Browse Targets →
                                </Link>
                            </div>
                        </div>
                    </div>
                </section>

                {/* 4. DISCOVERY ROW: FIELD FACT OF THE DAY + CLOSEST WONDER RADAR */}
                <section className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    {/* Left: Daily Specimen Spotlight / Field Fact of the Day */}
                    {dailySpotlight && (
                        <div className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 flex flex-col justify-between gap-4">
                            <div className="flex items-start gap-4">
                                <div className="w-24 h-24 rounded-2xl bg-[#F7F3E8] border-2 border-[#162A20] p-2 flex items-center justify-center shrink-0">
                                    <img
                                        src={
                                            isUnlocked(dailySpotlight.name)
                                                ? speciesThumbUrl(dailySpotlight.name)
                                                : speciesSilhouetteUrl(
                                                      dailySpotlight.name
                                                  )
                                        }
                                        alt={dailySpotlight.name}
                                        className="w-full h-full object-contain"
                                    />
                                </div>
                                <div className="space-y-1.5 min-w-0 flex-1">
                                    <div className="flex flex-wrap items-center gap-1.5">
                                        <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31]">
                                            FIELD FACT OF THE DAY
                                        </span>
                                        <span
                                            className={`px-2 py-0.5 rounded-full border font-mono-tech text-[9px] font-extrabold uppercase ${getEncounterTierBadgeClass(
                                                dailySpotlight.encounter_tier
                                            )}`}
                                        >
                                            {dailySpotlight.encounter_tier || 'Native'}
                                        </span>
                                        <span className="px-2 py-0.5 rounded bg-[#EAE3D2] font-mono-tech text-[9px] font-extrabold uppercase text-[#162A20]">
                                            {isUnlocked(dailySpotlight.name)
                                                ? 'INKED'
                                                : 'UN-INKED'}
                                        </span>
                                    </div>
                                    <h2 className="font-editorial text-2xl sm:text-3xl text-[#162A20] leading-none">
                                        {dailySpotlight.name}
                                    </h2>
                                    <p className="font-mono-tech text-[10px] font-bold text-[#5A655E]">
                                        {[
                                            dailySpotlight.zone,
                                            dailySpotlight.activity_window,
                                        ]
                                            .filter(Boolean)
                                            .join(' · ')}
                                    </p>
                                </div>
                            </div>

                            <p className="text-xs sm:text-sm text-[#162A20]/90 bg-[#F7F3E8] p-3.5 rounded-xl border border-[#162A20]/20 leading-relaxed">
                                {dailySpotlight.fun_facts?.[0] ||
                                    dailySpotlight.description}
                            </p>

                            <div className="flex items-center justify-between gap-2">
                                <Link
                                    href={`/anidex?species=${encodeURIComponent(
                                        dailySpotlight.name
                                    )}`}
                                    className="tactile-btn px-4 py-2 rounded-full bg-[#162A20] hover:bg-[#234733] text-[#F4DE9B] font-extrabold text-xs uppercase tracking-wider inline-flex items-center gap-1.5"
                                >
                                    <span>Open Field Card →</span>
                                </Link>
                            </div>
                        </div>
                    )}

                    {/* Right: Closest Un-Inked Wonder / Bucket-List Radar */}
                    {wonderRadar && (
                        <div className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 flex flex-col justify-between gap-4">
                            <div className="flex items-start gap-4">
                                <div className="w-24 h-24 rounded-2xl bg-[#EAE3D2] border-2 border-[#162A20] p-2 flex items-center justify-center shrink-0">
                                    <img
                                        src={speciesSilhouetteUrl(
                                            wonderRadar.species.name
                                        )}
                                        alt={wonderRadar.species.name}
                                        className="w-full h-full object-contain"
                                    />
                                </div>
                                <div className="space-y-1.5 min-w-0 flex-1">
                                    <div className="flex flex-wrap items-center gap-1.5">
                                        <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#234733] flex items-center gap-1">
                                            <Eye size={11} />
                                            <span>BUCKET-LIST RADAR</span>
                                        </span>
                                        <span
                                            className={`px-2 py-0.5 rounded-full border font-mono-tech text-[9px] font-extrabold uppercase ${getEncounterTierBadgeClass(
                                                wonderRadar.species.encounter_tier
                                            )}`}
                                        >
                                            {wonderRadar.species.encounter_tier ||
                                                'Wonder'}
                                        </span>
                                    </div>
                                    <h2 className="font-editorial text-2xl sm:text-3xl text-[#162A20] leading-none">
                                        {wonderRadar.species.name}
                                    </h2>
                                    <p className="font-mono-tech text-[11px] font-extrabold text-[#C84B31]">
                                        {wonderRadar.miles !== null
                                            ? `~${wonderRadar.miles.toLocaleString()} miles to ${wonderRadar.hotspotLabel}`
                                            : `Hotspot: ${wonderRadar.hotspotLabel}`}
                                    </p>
                                </div>
                            </div>

                            <div className="bg-[#F7F3E8] p-3.5 rounded-xl border border-[#162A20]/20 text-xs text-[#5A655E] font-medium space-y-1">
                                <p>
                                    <span className="font-extrabold text-[#162A20]">
                                        Nearest Weekend Park Spotlight:
                                    </span>{' '}
                                    {nearestPark
                                        ? `${nearestPark.park.name} (~${Math.round(
                                              nearestPark.distKm * 0.621371
                                          )} mi)`
                                        : SAMPLE_SPOT.label}
                                </p>
                                <p>
                                    Plan a trip toward{' '}
                                    <span className="font-bold text-[#162A20]">
                                        {wonderRadar.hotspotLabel}
                                    </span>{' '}
                                    to turn this un-inked plate into your next prized print.
                                </p>
                            </div>

                            <div className="flex flex-wrap items-center gap-2">
                                <Link
                                    href={`/map?park=${encodeURIComponent(
                                        wonderRadar.park?.name ||
                                            nearestPark?.park.name ||
                                            'Great Smoky Mountains NP'
                                    )}`}
                                    className="tactile-btn px-4 py-2 rounded-full bg-[#234733] text-[#F4DE9B] font-extrabold text-xs uppercase tracking-wider inline-flex items-center gap-1.5"
                                >
                                    <span>Explore Park on Atlas →</span>
                                </Link>
                                <Link
                                    href={`/anidex?species=${encodeURIComponent(
                                        wonderRadar.species.name
                                    )}`}
                                    className="px-3.5 py-2 rounded-full border-2 border-[#162A20] bg-[#F7F3E8] hover:bg-[#F4DE9B] font-extrabold text-xs uppercase tracking-wider text-[#162A20]"
                                >
                                    View Plate
                                </Link>
                            </div>
                        </div>
                    )}
                </section>

                {/* 5. CAMPFIRE PULSE (INTERACTIVE SOCIAL · ZERO FREE-TEXT) */}
                <section className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-3 border-b-2 border-[#162A20]/15 pb-3">
                        <div>
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1.5">
                                <Users size={12} />
                                <span>CAMPFIRE SOCIAL</span>
                            </span>
                            <h2 className="font-editorial text-2xl sm:text-3xl text-[#162A20] leading-none mt-1">
                                Latest Polaroids From the Trail
                            </h2>
                        </div>

                        <div className="flex items-center gap-2">
                            <div className="inline-flex rounded-full border-2 border-[#162A20] bg-[#EAE3D2] p-0.5">
                                <button
                                    type="button"
                                    onClick={() => setCampfireFilter('all')}
                                    className={`px-3 py-1 rounded-full font-mono-tech text-[10px] font-extrabold uppercase tracking-wider cursor-pointer transition-colors ${
                                        campfireFilter === 'all'
                                            ? 'bg-[#162A20] text-[#F4DE9B]'
                                            : 'text-[#162A20]'
                                    }`}
                                >
                                    All Rangers
                                </button>
                                <button
                                    type="button"
                                    onClick={() => setCampfireFilter('friends')}
                                    className={`px-3 py-1 rounded-full font-mono-tech text-[10px] font-extrabold uppercase tracking-wider cursor-pointer transition-colors ${
                                        campfireFilter === 'friends'
                                            ? 'bg-[#162A20] text-[#F4DE9B]'
                                            : 'text-[#162A20]'
                                    }`}
                                >
                                    Friends
                                </button>
                            </div>
                            <Link
                                href="/anidex"
                                className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#C84B31] hover:underline hidden sm:inline"
                            >
                                Explore Deck →
                            </Link>
                        </div>
                    </div>

                    {visibleCampfireFeed.length > 0 ? (
                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3.5">
                            {visibleCampfireFeed.map((item) => (
                                <div
                                    key={item.id}
                                    className="bg-[#F7F3E8] p-3 rounded-2xl border-2 border-[#162A20] tactile-shadow-sm flex flex-col justify-between gap-2.5"
                                >
                                    <div className="space-y-2">
                                        <div className="flex items-center justify-between gap-2">
                                            <div className="flex items-center gap-2 min-w-0">
                                                <img
                                                    src={`/mascot/${item.avatarPika}`}
                                                    alt={item.username}
                                                    className="w-7 h-7 rounded-full bg-[#F4DE9B] border border-[#162A20] p-0.5 object-contain shrink-0"
                                                />
                                                <span className="font-mono-tech text-[11px] font-extrabold text-[#162A20] truncate">
                                                    @{item.username}
                                                </span>
                                            </div>
                                            {item.isFriend && (
                                                <span className="px-1.5 py-0.5 rounded bg-[#234733] text-[#F4DE9B] font-mono-tech text-[8px] font-extrabold uppercase">
                                                    Friend
                                                </span>
                                            )}
                                        </div>

                                        <Link
                                            href={`/anidex?species=${encodeURIComponent(
                                                item.species
                                            )}`}
                                            className="block group space-y-1.5"
                                        >
                                            <div className="h-32 rounded-xl border border-[#162A20] bg-[#EAE3D2] overflow-hidden">
                                                <img
                                                    src={
                                                        item.imageUrl ||
                                                        speciesIconUrl(item.species)
                                                    }
                                                    alt={item.species}
                                                    className="w-full h-full object-cover group-hover:scale-105 transition-transform"
                                                />
                                            </div>
                                            <div>
                                                <p className="font-extrabold text-sm text-[#162A20] truncate group-hover:text-[#C84B31] transition-colors">
                                                    {item.species}
                                                </p>
                                                <p className="font-mono-tech text-[10px] font-bold text-[#C84B31] truncate">
                                                    {item.stamp}
                                                </p>
                                            </div>
                                        </Link>
                                    </div>

                                    {/* Interactive Campfire Stamp Bar (No peer-to-peer free text) */}
                                    <div className="pt-2 border-t border-dashed border-[#162A20]/25 flex flex-wrap items-center gap-1.5">
                                        <button
                                            type="button"
                                            onClick={() => handleToggleConfirm(item)}
                                            className={`px-2 py-1 rounded-full border font-mono-tech text-[9px] font-extrabold inline-flex items-center gap-1 cursor-pointer transition-colors ${
                                                item.confirmedByMe
                                                    ? 'bg-[#234733] text-[#F4DE9B] border-[#162A20]'
                                                    : 'bg-[#FBF8F1] hover:bg-[#F4DE9B] text-[#162A20] border-[#162A20]/40'
                                            }`}
                                        >
                                            <ThumbsUp size={10} />
                                            <span>Confirm ID · {item.confirmCount}</span>
                                        </button>
                                        <button
                                            type="button"
                                            onClick={() =>
                                                handleToggleReaction(item, 'great_shot')
                                            }
                                            className={`px-2 py-1 rounded-full border font-mono-tech text-[9px] font-extrabold inline-flex items-center gap-1 cursor-pointer transition-colors ${
                                                item.greatShotByMe
                                                    ? 'bg-[#E8B84B] text-[#162A20] border-[#162A20]'
                                                    : 'bg-[#FBF8F1] hover:bg-[#F4DE9B] text-[#162A20] border-[#162A20]/40'
                                            }`}
                                        >
                                            <Sparkles size={9} />
                                            <span>Great Shot · {item.greatShotCount}</span>
                                        </button>
                                        <button
                                            type="button"
                                            onClick={() =>
                                                handleToggleReaction(item, 'rare_find')
                                            }
                                            className={`px-2 py-1 rounded-full border font-mono-tech text-[9px] font-extrabold inline-flex items-center gap-1 cursor-pointer transition-colors ${
                                                item.rareFindByMe
                                                    ? 'bg-[#C84B31] text-[#FBF8F1] border-[#162A20]'
                                                    : 'bg-[#FBF8F1] hover:bg-[#F4DE9B] text-[#162A20] border-[#162A20]/40'
                                            }`}
                                        >
                                            <Flame size={9} />
                                            <span>Rare Find · {item.rareFindCount}</span>
                                        </button>
                                    </div>
                                </div>
                            ))}
                        </div>
                    ) : (
                        <div className="bg-[#F7F3E8] rounded-2xl border-2 border-dashed border-[#162A20]/30 p-6 text-center space-y-2">
                            <p className="font-editorial text-xl text-[#162A20]">
                                {campfireFilter === 'friends'
                                    ? 'No Friend Sightings Around the Campfire Yet'
                                    : 'No Public Campfire Polaroids Yet'}
                            </p>
                            <p className="text-xs text-[#5A655E]">
                                {campfireFilter === 'friends'
                                    ? 'Add trail friends on your Ranger Pass (/you) to filter sightings here.'
                                    : 'Spot an animal on /spot or preview locally with ?demo=1 to see community cards here.'}
                            </p>
                        </div>
                    )}
                </section>
            </div>

            <FieldFooter />
        </main>
    );
}
