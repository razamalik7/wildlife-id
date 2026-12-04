'use client';

import { useState, useEffect, useMemo } from 'react';
import dynamic from 'next/dynamic';
import Link from 'next/link';
import {
    Award,
    Camera,
    Compass,
    MapPin,
    Sparkles,
    CheckCircle,
    ChevronRight,
    LogOut,
    Shield,
    Users,
    UserPlus,
    Check,
    X,
} from 'lucide-react';
import { supabase } from '@/lib/supabase';
import AppHeader from '@/components/AppHeader';
import AuthModal from '@/components/AuthModal';
import FieldFooter from '@/components/FieldFooter';
import { BiomeIcon } from '@/components/FieldIcons';
import { useApp, SpeciesInfo, AnimalEntry } from '@/lib/AppContext';
import {
    EcosystemId,
    formatLocationStamp,
    findNearestPark,
    getEncounterTierBadgeClass,
    getSpeciesEcosystems,
    ParkRecord,
} from '@/lib/ecosystems';
import { speciesThumbUrl, speciesSilhouetteUrl } from '@/lib/species';

const PolaroidLightbox = dynamic(() => import('@/components/PolaroidLightbox'), {
    ssr: false,
});

const TIER_RANK: Record<string, number> = {
    Abundant: 1,
    Familiar: 1,
    Sporadic: 2,
    Elusive: 3,
    Scarce: 4,
    Wonder: 5,
    Anomaly: 6,
};

interface CollectionSpec {
    id: string;
    title: string;
    subtitle: string;
    biomeId?: EcosystemId;
    tier?: string;
    species: SpeciesInfo[];
}

const CURATED_SETS: Array<{
    id: string;
    title: string;
    subtitle: string;
    tierTag: string;
    names: string[];
}> = [
    {
        id: 'apex-predators',
        title: 'North American Apex Predators',
        subtitle: 'Top carnivores across forest, tundra & desert',
        tierTag: 'Scarce · Wonder',
        names: [
            'Mountain Lion',
            'Grizzly Bear',
            'Gray Wolf',
            'Jaguar',
            'Polar Bear',
            'Wolverine',
            'Bobcat',
            'American Alligator',
        ],
    },
    {
        id: 'backyard-staples',
        title: 'Backyard & Trail Staples',
        subtitle: 'Everyday neighbors you meet within ten minutes of the trailhead',
        tierTag: 'Abundant',
        names: [
            'Eastern Gray Squirrel',
            'Northern Cardinal',
            'Blue Jay',
            'Raccoon',
            'Eastern Cottontail',
            'White-tailed Deer',
            'Virginia Opossum',
            'Groundhog',
        ],
    },
    {
        id: 'arctic-expedition',
        title: 'Arctic & Tundra Expedition',
        subtitle: 'Far-north specialists adapted to sea ice & permafrost',
        tierTag: 'Elusive · Wonder',
        names: [
            'Polar Bear',
            'Arctic Fox',
            'Caribou',
            'Muskox',
            'Snowy Owl',
            'Walrus',
            'Thinhorn Sheep',
            'Wolverine',
        ],
    },
    {
        id: 'night-shift',
        title: 'The Night Shift',
        subtitle: 'Nocturnal and crepuscular wildlife spotted after dusk',
        tierTag: 'Mixed Tiers',
        names: [
            'Great Horned Owl',
            'Barn Owl',
            'Raccoon',
            'Virginia Opossum',
            'Striped Skunk',
            'Spotted Salamander',
            'American Badger',
            'Bobcat',
        ],
    },
];

export default function YouPage() {
    const {
        user,
        isDemoUser,
        canUseDemoPreview,
        signInAsDemoRanger,
        signOut,
        allSpecies,
        anidex,
        isUnlocked,
        getStaticInfo,
    } = useApp();

    const [parks, setParks] = useState<ParkRecord[]>([]);
    const [showAuthModal, setShowAuthModal] = useState(false);
    const [collectionTab, setCollectionTab] = useState<
        'biome_rarity' | 'parks' | 'curated'
    >('biome_rarity');
    const [expandedSetId, setExpandedSetId] = useState<string | null>(null);
    const [lightboxState, setLightboxState] = useState<{
        speciesInfo: SpeciesInfo;
        entries: AnimalEntry[];
        initialIndex: number;
    } | null>(null);

    // Ranger Profile & Campfire Friends state
    const PIKA_AVATARS = [
        'pika-face-friendly.png',
        'pika-face-excited.png',
        'pika-face-curious.png',
        'pika-face-side.png',
    ];
    const [username, setUsername] = useState('');
    const [displayName, setDisplayName] = useState('');
    const [avatarPika, setAvatarPika] = useState('pika-face-friendly.png');
    const [profileSaving, setProfileSaving] = useState(false);
    const [profileMsg, setProfileMsg] = useState<string | null>(null);

    const [friendHandleInput, setFriendHandleInput] = useState('');
    const [friendStatusMsg, setFriendStatusMsg] = useState<string | null>(null);
    const [friendships, setFriendships] = useState<
        Array<{
            id: string;
            peerId: string;
            username: string;
            displayName: string;
            avatarPika: string;
            status: 'pending' | 'accepted';
            direction: 'incoming' | 'outgoing';
        }>
    >([]);

    useEffect(() => {
        fetch('/parks.json')
            .then((r) => r.json())
            .then((data: ParkRecord[]) => setParks(data))
            .catch(() => {});
    }, []);

    // Load Ranger profile + Campfire friends
    useEffect(() => {
        if (!user) return;
        if (isDemoUser) {
            try {
                const saved = localStorage.getItem('rustle_demo_profile');
                if (saved) {
                    const p = JSON.parse(saved);
                    setUsername(p.username || 'demo_ranger');
                    setDisplayName(p.displayName || 'Demo Ranger');
                    setAvatarPika(p.avatarPika || 'pika-face-friendly.png');
                } else {
                    setUsername('demo_ranger');
                    setDisplayName('Demo Ranger');
                }
            } catch {}
            setFriendships([
                {
                    id: 'demo-fr-1',
                    peerId: 'demo-friend-maya',
                    username: 'trail_maya',
                    displayName: 'Maya R.',
                    avatarPika: 'pika-face-excited.png',
                    status: 'accepted',
                    direction: 'incoming',
                },
                {
                    id: 'demo-fr-2',
                    peerId: 'demo-friend-leo',
                    username: 'alpine_leo',
                    displayName: 'Leo K.',
                    avatarPika: 'pika-face-curious.png',
                    status: 'accepted',
                    direction: 'outgoing',
                },
            ]);
            return;
        }

        let cancelled = false;
        async function loadProfileAndFriends() {
            const defaultHandle = (user?.email?.split('@')[0] || 'ranger')
                .toLowerCase()
                .replace(/[^a-z0-9_]/g, '_');

            const { data: prof } = await supabase
                .from('profiles')
                .select('*')
                .eq('id', user!.id)
                .maybeSingle();

            if (!cancelled) {
                if (prof) {
                    setUsername(prof.username || defaultHandle);
                    setDisplayName(prof.display_name || '');
                    setAvatarPika(prof.avatar_pika || 'pika-face-friendly.png');
                } else {
                    setUsername(defaultHandle);
                    setDisplayName(
                        user?.user_metadata?.full_name ||
                            user?.email?.split('@')[0] ||
                            'Field Ranger'
                    );
                }
            }

            const { data: fRows } = await supabase
                .from('friendships')
                .select('id, requester_id, addressee_id, status')
                .or(`requester_id.eq.${user!.id},addressee_id.eq.${user!.id}`);

            if (!fRows || cancelled) return;

            const peerIds = fRows.map((r: any) =>
                r.requester_id === user!.id ? r.addressee_id : r.requester_id
            );
            const { data: peerProfs } =
                peerIds.length > 0
                    ? await supabase
                          .from('profiles')
                          .select('id, username, display_name, avatar_pika')
                          .in('id', peerIds)
                    : { data: [] as any[] };

            const peerMap = new Map<string, any>();
            for (const p of peerProfs || []) peerMap.set(p.id, p);

            if (!cancelled) {
                setFriendships(
                    fRows.map((r: any) => {
                        const peerId =
                            r.requester_id === user!.id ? r.addressee_id : r.requester_id;
                        const p = peerMap.get(peerId);
                        return {
                            id: r.id,
                            peerId,
                            username: p?.username || `ranger_${String(peerId).slice(0, 5)}`,
                            displayName: p?.display_name || p?.username || 'Field Ranger',
                            avatarPika: p?.avatar_pika || 'pika-face-friendly.png',
                            status: r.status,
                            direction:
                                r.requester_id === user!.id ? 'outgoing' : 'incoming',
                        };
                    })
                );
            }
        }

        loadProfileAndFriends();
        return () => {
            cancelled = true;
        };
    }, [user?.id, isDemoUser]);

    const handleSaveProfile = async (e: React.FormEvent) => {
        e.preventDefault();
        if (!user) return;
        const cleanUser = username
            .trim()
            .toLowerCase()
            .replace(/[^a-z0-9_]/g, '_');
        if (!cleanUser) return;
        setProfileSaving(true);
        setProfileMsg(null);

        try {
            if (isDemoUser) {
                localStorage.setItem(
                    'rustle_demo_profile',
                    JSON.stringify({
                        username: cleanUser,
                        displayName: displayName.trim() || 'Demo Ranger',
                        avatarPika,
                    })
                );
                setUsername(cleanUser);
                setProfileMsg('Demo profile updated locally!');
                return;
            }

            const { error } = await supabase.from('profiles').upsert({
                id: user.id,
                username: cleanUser,
                display_name: displayName.trim() || cleanUser,
                avatar_pika: avatarPika,
            });
            if (error) {
                setProfileMsg(error.message);
            } else {
                setUsername(cleanUser);
                setProfileMsg('Ranger Pass saved!');
            }
        } finally {
            setProfileSaving(false);
        }
    };

    const handleSendFriendRequest = async (e: React.FormEvent) => {
        e.preventDefault();
        if (!user) return;
        const targetHandle = friendHandleInput
            .trim()
            .replace(/^@/, '')
            .toLowerCase();
        if (!targetHandle) return;
        setFriendStatusMsg(null);

        if (isDemoUser) {
            if (targetHandle === username) {
                setFriendStatusMsg("That's your own handle!");
                return;
            }
            setFriendships((prev) => [
                ...prev,
                {
                    id: `demo-fr-${Date.now()}`,
                    peerId: `demo-${targetHandle}`,
                    username: targetHandle,
                    displayName: targetHandle,
                    avatarPika: 'pika-face-side.png',
                    status: 'pending',
                    direction: 'outgoing',
                },
            ]);
            setFriendHandleInput('');
            setFriendStatusMsg(`Sent demo request to @${targetHandle}`);
            return;
        }

        const { data: targetProf } = await supabase
            .from('profiles')
            .select('id, username, display_name, avatar_pika')
            .eq('username', targetHandle)
            .maybeSingle();

        if (!targetProf) {
            setFriendStatusMsg(`No Ranger found with handle @${targetHandle}.`);
            return;
        }
        if (targetProf.id === user.id) {
            setFriendStatusMsg("You can't add yourself!");
            return;
        }

        const { data: inserted, error } = await supabase
            .from('friendships')
            .insert({
                requester_id: user.id,
                addressee_id: targetProf.id,
                status: 'pending',
            })
            .select()
            .single();

        if (error) {
            setFriendStatusMsg(error.message);
        } else if (inserted) {
            setFriendships((prev) => [
                ...prev,
                {
                    id: inserted.id,
                    peerId: targetProf.id,
                    username: targetProf.username,
                    displayName: targetProf.display_name || targetProf.username,
                    avatarPika: targetProf.avatar_pika || 'pika-face-friendly.png',
                    status: 'pending',
                    direction: 'outgoing',
                },
            ]);
            setFriendHandleInput('');
            setFriendStatusMsg(`Friend request sent to @${targetProf.username}!`);
        }
    };

    const handleAcceptFriend = async (frId: string) => {
        setFriendships((prev) =>
            prev.map((f) => (f.id === frId ? { ...f, status: 'accepted' } : f))
        );
        if (!isDemoUser) {
            await supabase
                .from('friendships')
                .update({ status: 'accepted' })
                .eq('id', frId);
        }
    };

    const handleRemoveFriend = async (frId: string) => {
        setFriendships((prev) => prev.filter((f) => f.id !== frId));
        if (!isDemoUser) {
            await supabase.from('friendships').delete().eq('id', frId);
        }
    };

    const unlockedSpecies = useMemo(
        () => allSpecies.filter((s) => isUnlocked(s.name)),
        [allSpecies, anidex]
    );

    const highestTier = useMemo(() => {
        if (unlockedSpecies.length === 0) return null;
        let best = unlockedSpecies[0].encounter_tier || 'Abundant';
        for (const sp of unlockedSpecies) {
            const t = sp.encounter_tier || 'Abundant';
            if ((TIER_RANK[t] || 0) > (TIER_RANK[best] || 0)) {
                best = t;
            }
        }
        return best;
    }, [unlockedSpecies]);

    // Stamped parks matched from observation coordinates
    const parkPassports = useMemo(() => {
        if (!parks.length || !anidex.length) return [];
        const byPark = new Map<
            number,
            { park: ParkRecord; count: number; speciesNames: Set<string>; latestAt: number }
        >();
        for (const obs of anidex) {
            const matched = findNearestPark(obs.lat, obs.lng, parks, 45);
            if (!matched) continue;
            const existing = byPark.get(matched.park.id);
            const t = new Date(obs.timestamp).getTime();
            if (existing) {
                existing.count += 1;
                existing.speciesNames.add(obs.name);
                if (t > existing.latestAt) existing.latestAt = t;
            } else {
                byPark.set(matched.park.id, {
                    park: matched.park,
                    count: 1,
                    speciesNames: new Set([obs.name]),
                    latestAt: t,
                });
            }
        }
        return Array.from(byPark.values()).sort((a, b) => b.count - a.count);
    }, [parks, anidex]);

    // Red Dead Naturalist-style Biome x Rarity Sets
    const biomeRarityCollections = useMemo<CollectionSpec[]>(() => {
        const specs: Array<{
            id: string;
            title: string;
            subtitle: string;
            biomeId?: EcosystemId;
            tier?: string;
            filter: (s: SpeciesInfo) => boolean;
        }> = [
            {
                id: 'abundant-forest',
                title: 'Abundant Forest',
                subtitle: 'Woodland regulars from squirrels to white-tailed deer',
                biomeId: 'forest',
                tier: 'Abundant',
                filter: (s) =>
                    getSpeciesEcosystems(s).some((e) => e.id === 'forest') &&
                    s.encounter_tier === 'Abundant',
            },
            {
                id: 'sporadic-wetland',
                title: 'Sporadic Wetland',
                subtitle: 'Gators, beavers, ospreys & marsh wanderers',
                biomeId: 'wetland',
                tier: 'Sporadic',
                filter: (s) =>
                    getSpeciesEcosystems(s).some((e) => e.id === 'wetland') &&
                    s.encounter_tier === 'Sporadic',
            },
            {
                id: 'elusive-alpine',
                title: 'Elusive High Country',
                subtitle: 'Stealthy ridgeline dwellers across crags & timberline',
                biomeId: 'alpine',
                tier: 'Elusive',
                filter: (s) =>
                    getSpeciesEcosystems(s).some((e) => e.id === 'alpine') &&
                    s.encounter_tier === 'Elusive',
            },
            {
                id: 'coastal-watch',
                title: 'Coastal Tidewater Set',
                subtitle: 'Pinnipeds, pelicans, otters & shoreland species',
                biomeId: 'coastal',
                tier: 'Sporadic',
                filter: (s) =>
                    getSpeciesEcosystems(s).some((e) => e.id === 'coastal'),
            },
            {
                id: 'all-wonders',
                title: 'North American Wonders',
                subtitle: 'Every once-in-a-lifetime Wonder species in the Atlas',
                tier: 'Wonder',
                filter: (s) => s.encounter_tier === 'Wonder',
            },
            {
                id: 'all-anomalies',
                title: 'Out-of-Place Anomalies',
                subtitle: 'Rare exotics, escapees & hurricane-blown vagrants',
                tier: 'Anomaly',
                filter: (s) => s.encounter_tier === 'Anomaly',
            },
        ];

        return specs
            .map((spec) => ({
                id: spec.id,
                title: spec.title,
                subtitle: spec.subtitle,
                biomeId: spec.biomeId,
                tier: spec.tier,
                species: allSpecies.filter(spec.filter),
            }))
            .filter((c) => c.species.length > 0);
    }, [allSpecies]);

    const curatedCollections = useMemo<CollectionSpec[]>(() => {
        return CURATED_SETS.map((set) => ({
            id: set.id,
            title: set.title,
            subtitle: set.subtitle,
            tier: set.tierTag,
            species: set.names
                .map((n) => getStaticInfo(n))
                .filter((x): x is SpeciesInfo => Boolean(x)),
        })).filter((c) => c.species.length > 0);
    }, [allSpecies]);

    const sortedObservations = useMemo(
        () =>
            [...anidex].sort(
                (a, b) =>
                    new Date(b.timestamp).getTime() -
                    new Date(a.timestamp).getTime()
            ),
        [anidex]
    );

    const openEntryLightbox = (entry: AnimalEntry) => {
        const info = getStaticInfo(entry.name);
        if (!info) return;
        const speciesEntries = sortedObservations.filter(
            (e) => e.name === entry.name
        );
        const idx = speciesEntries.findIndex((e) => e.id === entry.id);
        setLightboxState({
            speciesInfo: info,
            entries: speciesEntries,
            initialIndex: Math.max(0, idx),
        });
    };

    const completedPatchesCount = [...biomeRarityCollections, ...curatedCollections].filter(
        (c) => c.species.length > 0 && c.species.every((s) => isUnlocked(s.name))
    ).length;

    const handleName = isDemoUser
        ? 'Demo Ranger'
        : user?.user_metadata?.full_name || user?.email?.split('@')[0] || 'Field Ranger';

    return (
        <main className="min-h-screen bg-[#EAE3D2] text-[#162A20] pb-24 md:pb-8 flex flex-col">
            <AppHeader />

            <div className="max-w-6xl mx-auto w-full px-4 sm:px-6 pt-6 space-y-6 flex-1">
                {/* 1. RANGER PASS BANNER */}
                {user ? (
                    <section className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow-lg p-5 sm:p-7">
                        <div className="flex flex-col md:flex-row md:items-center justify-between gap-5">
                            <div className="flex items-center gap-4">
                                <div className="w-20 h-20 rounded-2xl bg-[#F4DE9B] border-2 border-[#162A20] tactile-shadow-sm flex items-center justify-center p-1.5 shrink-0">
                                    <img
                                        src="/mascot/pika-celebrating.png"
                                        alt="Ranger Pass Mascot"
                                        className="w-full h-full object-contain"
                                    />
                                </div>
                                <div>
                                    <div className="flex flex-wrap items-center gap-2">
                                        <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31]">
                                            OFFICIAL FIELD PASS
                                        </span>
                                        {isDemoUser && (
                                            <span className="px-2 py-0.5 rounded-full bg-[#E8B84B] border border-[#162A20] font-mono-tech text-[9px] font-extrabold uppercase text-[#162A20]">
                                                DEMO PREVIEW
                                            </span>
                                        )}
                                    </div>
                                    <h1 className="font-editorial text-3xl sm:text-4xl text-[#162A20] leading-none mt-1">
                                        {handleName}
                                    </h1>
                                    <p className="font-mono-tech text-xs text-[#5A655E] font-bold mt-1">
                                        {user.email} · {completedPatchesCount} Field{' '}
                                        {completedPatchesCount === 1 ? 'Patch' : 'Patches'} Stamped
                                    </p>
                                </div>
                            </div>

                            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                                <div className="bg-[#F7F3E8] border-2 border-[#162A20] rounded-2xl px-3.5 py-2.5 tactile-shadow-sm">
                                    <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-wider text-[#5A655E] block">
                                        Species Inked
                                    </span>
                                    <span className="font-mono-tech text-xl font-extrabold text-[#162A20] mt-0.5 block">
                                        {unlockedSpecies.length}
                                        <span className="text-xs text-[#5A655E]">
                                            /{allSpecies.length || 100}
                                        </span>
                                    </span>
                                </div>

                                <div className="bg-[#F7F3E8] border-2 border-[#162A20] rounded-2xl px-3.5 py-2.5 tactile-shadow-sm">
                                    <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-wider text-[#5A655E] block">
                                        Sightings
                                    </span>
                                    <span className="font-mono-tech text-xl font-extrabold text-[#C84B31] mt-0.5 block">
                                        {anidex.length}
                                    </span>
                                </div>

                                <div className="bg-[#F7F3E8] border-2 border-[#162A20] rounded-2xl px-3.5 py-2.5 tactile-shadow-sm">
                                    <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-wider text-[#5A655E] block">
                                        Parks Stamped
                                    </span>
                                    <span className="font-mono-tech text-xl font-extrabold text-[#234733] mt-0.5 block">
                                        {parkPassports.length}
                                    </span>
                                </div>

                                <div className="bg-[#F7F3E8] border-2 border-[#162A20] rounded-2xl px-3.5 py-2.5 tactile-shadow-sm">
                                    <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-wider text-[#5A655E] block">
                                        Top Rarity
                                    </span>
                                    {highestTier ? (
                                        <span
                                            className={`inline-block mt-1 px-2 py-0.5 rounded-full border font-mono-tech text-[10px] font-extrabold uppercase ${getEncounterTierBadgeClass(
                                                highestTier
                                            )}`}
                                        >
                                            {highestTier}
                                        </span>
                                    ) : (
                                        <span className="font-mono-tech text-sm font-extrabold text-[#5A655E] mt-1 block">
                                            None yet
                                        </span>
                                    )}
                                </div>
                            </div>
                        </div>
                    </section>
                ) : (
                    <section className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow-lg p-7 sm:p-10 text-center space-y-4">
                        <img
                            src="/mascot/pika-scouting.png"
                            alt="Scouting Pika"
                            className="w-24 h-24 mx-auto object-contain"
                        />
                        <div className="space-y-1.5">
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] block">
                                RANGER FIELD PASS &amp; COLLECTIONS
                            </span>
                            <h1 className="font-editorial text-3xl sm:text-4xl text-[#162A20]">
                                Stamp Your Wildlife Journal
                            </h1>
                            <p className="text-sm text-[#5A655E] max-w-lg mx-auto font-medium">
                                Sign in to track Biome × Rarity collections, collect National Park
                                Passport stamps, and browse all your field Polaroids in one place.
                            </p>
                        </div>

                        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
                            <button
                                onClick={() => setShowAuthModal(true)}
                                className="tactile-btn px-6 py-3 rounded-full bg-[#C84B31] hover:bg-[#b23f27] text-[#FBF8F1] font-extrabold text-xs uppercase tracking-widest cursor-pointer"
                            >
                                Sign In / Issue Field Pass
                            </button>
                            {canUseDemoPreview && (
                                <button
                                    onClick={signInAsDemoRanger}
                                    className="tactile-btn px-5 py-3 rounded-full bg-[#E8B84B] hover:bg-[#F4DE9B] text-[#162A20] font-extrabold text-xs uppercase tracking-widest cursor-pointer"
                                >
                                    Preview as Demo Ranger
                                </button>
                            )}
                        </div>
                    </section>
                )}

                {/* 2. COLLECTIONS & FIELD PATCHES (RED DEAD NATURALIST STYLE) */}
                <section className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 space-y-5">
                    <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b-2 border-[#162A20]/15 pb-4">
                        <div>
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1.5">
                                <Award size={13} />
                                <span>NATURALIST COLLECTIONS &amp; FIELD PATCHES</span>
                            </span>
                            <h2 className="font-editorial text-2xl sm:text-3xl text-[#162A20] leading-none mt-1">
                                Complete Sets Across North America
                            </h2>
                        </div>

                        <div className="flex flex-wrap gap-1.5">
                            {[
                                { id: 'biome_rarity', label: 'Biome × Rarity' },
                                {
                                    id: 'parks',
                                    label: `Park Passports (${parkPassports.length})`,
                                },
                                { id: 'curated', label: 'Curated Sets' },
                            ].map((tab) => (
                                <button
                                    key={tab.id}
                                    onClick={() =>
                                        setCollectionTab(tab.id as typeof collectionTab)
                                    }
                                    className={`px-3.5 py-1.5 rounded-full border-2 border-[#162A20] font-mono-tech text-[11px] font-extrabold uppercase tracking-wider cursor-pointer transition-all ${
                                        collectionTab === tab.id
                                            ? 'bg-[#162A20] text-[#F4DE9B] tactile-shadow-sm'
                                            : 'bg-[#F7F3E8] text-[#162A20] hover:bg-[#F4DE9B]'
                                    }`}
                                >
                                    {tab.label}
                                </button>
                            ))}
                        </div>
                    </div>

                    {collectionTab === 'parks' ? (
                        parkPassports.length > 0 ? (
                            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3.5">
                                {parkPassports.map(({ park, count, speciesNames }) => (
                                    <Link
                                        key={park.id}
                                        href={`/map?park=${encodeURIComponent(park.name)}`}
                                        className="bg-[#F7F3E8] hover:bg-[#F4DE9B]/40 border-2 border-[#162A20] rounded-2xl p-4 tactile-shadow-sm flex flex-col justify-between gap-3 transition-all"
                                    >
                                        <div className="flex items-start justify-between gap-2">
                                            <div>
                                                <span className="font-mono-tech text-[9px] font-extrabold uppercase tracking-widest text-[#C84B31] block">
                                                    {park.state}, {park.country} · STAMPED
                                                </span>
                                                <h3 className="font-extrabold text-base text-[#162A20] leading-snug mt-0.5">
                                                    {park.name}
                                                </h3>
                                            </div>
                                            <span className="px-2 py-1 rounded-full bg-[#234733] text-[#F4DE9B] font-mono-tech text-[10px] font-extrabold shrink-0">
                                                {count} {count === 1 ? 'log' : 'logs'}
                                            </span>
                                        </div>

                                        <div className="flex flex-wrap gap-1">
                                            {Array.from(speciesNames)
                                                .slice(0, 4)
                                                .map((spName) => (
                                                    <span
                                                        key={spName}
                                                        className="px-2 py-0.5 rounded-full bg-[#FBF8F1] border border-[#162A20]/40 font-mono-tech text-[10px] font-bold text-[#162A20]"
                                                    >
                                                        {spName}
                                                    </span>
                                                ))}
                                        </div>

                                        <span className="font-mono-tech text-[10px] font-extrabold uppercase text-[#234733] flex items-center gap-1">
                                            <MapPin size={11} />
                                            <span>Inspect Park on Atlas →</span>
                                        </span>
                                    </Link>
                                ))}
                            </div>
                        ) : (
                            <div className="bg-[#F7F3E8] rounded-2xl border-2 border-dashed border-[#162A20]/30 p-8 text-center space-y-2">
                                <Compass className="w-8 h-8 text-[#C84B31] mx-auto" />
                                <p className="font-editorial text-2xl text-[#162A20]">
                                    No Park Passports Stamped Yet
                                </p>
                                <p className="text-xs text-[#5A655E] font-medium max-w-md mx-auto">
                                    Log an animal inside or near any North American park, refuge, or
                                    forest to earn its stamp here.
                                </p>
                            </div>
                        )
                    ) : (
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                            {(collectionTab === 'biome_rarity'
                                ? biomeRarityCollections
                                : curatedCollections
                            ).map((col) => {
                                const foundCount = col.species.filter((s) =>
                                    isUnlocked(s.name)
                                ).length;
                                const totalCount = col.species.length;
                                const pct = Math.round((foundCount / totalCount) * 100);
                                const isComplete = foundCount === totalCount && totalCount > 0;
                                const isOpen = expandedSetId === col.id;

                                return (
                                    <div
                                        key={col.id}
                                        className={`rounded-2xl border-2 border-[#162A20] p-4 tactile-shadow-sm transition-colors ${
                                            isComplete ? 'bg-[#F4DE9B]/35' : 'bg-[#F7F3E8]'
                                        }`}
                                    >
                                        <div className="flex items-start justify-between gap-2">
                                            <div className="flex items-start gap-2.5">
                                                {col.biomeId ? (
                                                    <div className="w-9 h-9 rounded-xl bg-[#FBF8F1] border-2 border-[#162A20] flex items-center justify-center shrink-0">
                                                        <BiomeIcon id={col.biomeId} size={20} />
                                                    </div>
                                                ) : (
                                                    <div className="w-9 h-9 rounded-xl bg-[#162A20] text-[#F4DE9B] border-2 border-[#162A20] flex items-center justify-center shrink-0">
                                                        <Sparkles size={16} />
                                                    </div>
                                                )}
                                                <div>
                                                    <div className="flex flex-wrap items-center gap-1.5">
                                                        <h3 className="font-extrabold text-sm sm:text-base text-[#162A20] leading-tight">
                                                            {col.title}
                                                        </h3>
                                                        {col.tier && (
                                                            <span
                                                                className={`px-2 py-0.5 rounded-full border font-mono-tech text-[9px] font-extrabold uppercase ${getEncounterTierBadgeClass(
                                                                    col.tier
                                                                )}`}
                                                            >
                                                                {col.tier}
                                                            </span>
                                                        )}
                                                    </div>
                                                    <p className="text-xs text-[#5A655E] mt-0.5">
                                                        {col.subtitle}
                                                    </p>
                                                </div>
                                            </div>

                                            {isComplete ? (
                                                <span className="px-2.5 py-1 rounded-full bg-[#234733] text-[#F4DE9B] font-mono-tech text-[10px] font-extrabold uppercase shrink-0 inline-flex items-center gap-1">
                                                    <CheckCircle size={11} />
                                                    <span>Stamped</span>
                                                </span>
                                            ) : (
                                                <span className="font-mono-tech text-xs font-extrabold text-[#162A20] shrink-0">
                                                    {foundCount}/{totalCount}
                                                </span>
                                            )}
                                        </div>

                                        {/* Progress bar */}
                                        <div className="mt-3 flex items-center gap-2.5">
                                            <div className="flex-1 h-2.5 bg-[#EAE3D2] rounded-full border border-[#162A20]/40 overflow-hidden">
                                                <div
                                                    className="h-full bg-[#C84B31] transition-all duration-300"
                                                    style={{ width: `${pct}%` }}
                                                />
                                            </div>
                                            <button
                                                type="button"
                                                onClick={() =>
                                                    setExpandedSetId(isOpen ? null : col.id)
                                                }
                                                className="font-mono-tech text-[10px] font-extrabold uppercase text-[#C84B31] hover:underline flex items-center gap-0.5 cursor-pointer shrink-0"
                                            >
                                                <span>{isOpen ? 'Hide List' : 'View Species'}</span>
                                                <ChevronRight
                                                    size={12}
                                                    className={`transition-transform ${
                                                        isOpen ? 'rotate-90' : ''
                                                    }`}
                                                />
                                            </button>
                                        </div>

                                        {isOpen && (
                                            <div className="mt-3 pt-3 border-t border-[#162A20]/15 grid grid-cols-2 sm:grid-cols-3 gap-1.5">
                                                {col.species.map((sp) => {
                                                    const unl = isUnlocked(sp.name);
                                                    return (
                                                        <Link
                                                            key={sp.name}
                                                            href={`/anidex?species=${encodeURIComponent(
                                                                sp.name
                                                            )}`}
                                                            className={`flex items-center gap-2 px-2 py-1.5 rounded-xl border text-[11px] font-bold transition-colors ${
                                                                unl
                                                                    ? 'bg-[#F4DE9B]/70 border-[#162A20] text-[#162A20]'
                                                                    : 'bg-[#FBF8F1] border-[#162A20]/25 text-[#5A655E] hover:border-[#162A20]'
                                                            }`}
                                                        >
                                                            <img
                                                                src={
                                                                    unl
                                                                        ? speciesThumbUrl(sp.name)
                                                                        : speciesSilhouetteUrl(
                                                                              sp.name
                                                                          )
                                                                }
                                                                alt={sp.name}
                                                                className="w-6 h-6 object-contain shrink-0"
                                                            />
                                                            <span className="truncate">{sp.name}</span>
                                                        </Link>
                                                    );
                                                })}
                                            </div>
                                        )}
                                    </div>
                                );
                            })}
                        </div>
                    )}
                </section>

                {/* 3. RECENT POLAROIDS REEL */}
                <section className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 space-y-4">
                    <div className="flex items-center justify-between gap-2 border-b-2 border-[#162A20]/15 pb-3">
                        <div>
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1.5">
                                <Camera size={13} />
                                <span>RECENT FIELD POLAROIDS</span>
                            </span>
                            <h2 className="font-editorial text-2xl sm:text-3xl text-[#162A20] leading-none mt-1">
                                Tap Any Print to Inspect &amp; Flip
                            </h2>
                        </div>
                        <Link
                            href="/spot"
                            className="tactile-btn px-3.5 py-2 rounded-full bg-[#C84B31] text-[#FBF8F1] font-mono-tech text-[10px] font-extrabold uppercase tracking-wider shrink-0"
                        >
                            + Log New Sighting
                        </Link>
                    </div>

                    {sortedObservations.length > 0 ? (
                        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 gap-3.5">
                            {sortedObservations.slice(0, 8).map((obs) => {
                                const stamp = formatLocationStamp(obs.lat, obs.lng, parks);
                                return (
                                    <button
                                        key={obs.id}
                                        type="button"
                                        onClick={() => openEntryLightbox(obs)}
                                        className="bg-[#F7F3E8] hover:bg-[#F4DE9B]/50 p-2.5 pb-3 rounded-2xl border-2 border-[#162A20] tactile-shadow-sm hover:-translate-y-0.5 transition-all text-left cursor-pointer group"
                                    >
                                        <div className="aspect-square rounded-xl overflow-hidden border border-[#162A20] bg-[#EAE3D2]">
                                            <img
                                                src={obs.imageUrl || speciesThumbUrl(obs.name)}
                                                alt={obs.name}
                                                className="w-full h-full object-cover group-hover:scale-105 transition-transform duration-300"
                                            />
                                        </div>
                                        <p className="font-extrabold text-xs text-[#162A20] truncate mt-2">
                                            {obs.name}
                                        </p>
                                        <p className="font-mono-tech text-[10px] font-bold text-[#C84B31] truncate">
                                            {stamp}
                                        </p>
                                        <p className="font-mono-tech text-[9px] text-[#5A655E] mt-0.5">
                                            {new Date(obs.timestamp).toLocaleDateString()}
                                        </p>
                                    </button>
                                );
                            })}
                        </div>
                    ) : (
                        <div className="bg-[#F7F3E8] rounded-2xl border-2 border-dashed border-[#162A20]/30 p-8 text-center">
                            <p className="font-editorial text-2xl text-[#162A20]">
                                Your Polaroid Wall Awaits
                            </p>
                            <p className="text-xs text-[#5A655E] mt-1">
                                Spot wildlife on the Identify tab to stamp your first Polaroid print.
                            </p>
                        </div>
                    )}
                </section>

                {/* 4. RANGER HANDLE & CAMPFIRE FRIENDS */}
                {user && (
                    <section className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                        {/* Ranger Handle & Avatar */}
                        <form
                            onSubmit={handleSaveProfile}
                            className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 space-y-4"
                        >
                            <div className="border-b-2 border-[#162A20]/15 pb-3">
                                <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] block">
                                    RANGER HANDLE &amp; PIKA SEAL
                                </span>
                                <h2 className="font-editorial text-2xl text-[#162A20] leading-none mt-1">
                                    Your Campfire Identity
                                </h2>
                            </div>

                            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                                <div>
                                    <label className="block font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E] mb-1">
                                        @Username
                                    </label>
                                    <input
                                        type="text"
                                        value={username}
                                        onChange={(e) => setUsername(e.target.value)}
                                        placeholder="trail_ranger"
                                        className="w-full px-3 py-2 bg-[#F7F3E8] border-2 border-[#162A20] rounded-xl text-xs font-bold text-[#162A20] focus:outline-none focus:bg-white"
                                    />
                                </div>
                                <div>
                                    <label className="block font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E] mb-1">
                                        Display Name
                                    </label>
                                    <input
                                        type="text"
                                        value={displayName}
                                        onChange={(e) => setDisplayName(e.target.value)}
                                        placeholder="Field Ranger"
                                        className="w-full px-3 py-2 bg-[#F7F3E8] border-2 border-[#162A20] rounded-xl text-xs font-bold text-[#162A20] focus:outline-none focus:bg-white"
                                    />
                                </div>
                            </div>

                            <div>
                                <span className="block font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#5A655E] mb-1.5">
                                    Avatar Pika
                                </span>
                                <div className="flex items-center gap-2.5">
                                    {PIKA_AVATARS.map((av) => (
                                        <button
                                            key={av}
                                            type="button"
                                            onClick={() => setAvatarPika(av)}
                                            className={`w-12 h-12 rounded-2xl border-2 p-1 cursor-pointer transition-all ${
                                                avatarPika === av
                                                    ? 'bg-[#F4DE9B] border-[#162A20] tactile-shadow-sm scale-105'
                                                    : 'bg-[#F7F3E8] border-[#162A20]/30 hover:border-[#162A20]'
                                            }`}
                                        >
                                            <img
                                                src={`/mascot/${av}`}
                                                alt={av}
                                                className="w-full h-full object-contain"
                                            />
                                        </button>
                                    ))}
                                </div>
                            </div>

                            <div className="flex items-center justify-between gap-2 pt-1">
                                <button
                                    type="submit"
                                    disabled={profileSaving}
                                    className="tactile-btn px-5 py-2 rounded-full bg-[#162A20] text-[#F4DE9B] text-xs font-extrabold uppercase tracking-wider cursor-pointer disabled:opacity-50"
                                >
                                    {profileSaving ? 'Saving...' : 'Save Handle'}
                                </button>
                                {profileMsg && (
                                    <span className="font-mono-tech text-[11px] font-bold text-[#234733]">
                                        {profileMsg}
                                    </span>
                                )}
                            </div>
                        </form>

                        {/* Campfire Friends */}
                        <div className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 space-y-4">
                            <div className="border-b-2 border-[#162A20]/15 pb-3">
                                <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1.5">
                                    <Users size={12} />
                                    <span>CAMPFIRE CIRCLE</span>
                                </span>
                                <h2 className="font-editorial text-2xl text-[#162A20] leading-none mt-1">
                                    Trail Friends ({friendships.filter((f) => f.status === 'accepted').length})
                                </h2>
                            </div>

                            <form onSubmit={handleSendFriendRequest} className="flex gap-2">
                                <input
                                    type="text"
                                    value={friendHandleInput}
                                    onChange={(e) => setFriendHandleInput(e.target.value)}
                                    placeholder="Add Ranger by @username..."
                                    className="flex-1 px-3 py-2 bg-[#F7F3E8] border-2 border-[#162A20] rounded-xl text-xs font-bold text-[#162A20] focus:outline-none focus:bg-white"
                                />
                                <button
                                    type="submit"
                                    className="tactile-btn px-4 py-2 rounded-xl bg-[#C84B31] text-[#FBF8F1] text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 cursor-pointer shrink-0"
                                >
                                    <UserPlus size={13} />
                                    <span>Add</span>
                                </button>
                            </form>

                            {friendStatusMsg && (
                                <p className="font-mono-tech text-[11px] font-bold text-[#234733]">
                                    {friendStatusMsg}
                                </p>
                            )}

                            <div className="space-y-2 max-h-52 overflow-y-auto pr-1">
                                {friendships.length === 0 ? (
                                    <p className="text-xs text-[#5A655E] py-3">
                                        No Campfire friends yet. Share your @username so friends can compare Polaroids on Species Cards!
                                    </p>
                                ) : (
                                    friendships.map((fr) => (
                                        <div
                                            key={fr.id}
                                            className="flex items-center justify-between gap-2 px-3 py-2 rounded-xl bg-[#F7F3E8] border border-[#162A20]"
                                        >
                                            <div className="flex items-center gap-2.5 min-w-0">
                                                <img
                                                    src={`/mascot/${fr.avatarPika}`}
                                                    alt={fr.displayName}
                                                    className="w-8 h-8 rounded-full bg-[#F4DE9B] border border-[#162A20] p-0.5 object-contain shrink-0"
                                                />
                                                <div className="min-w-0">
                                                    <p className="text-xs font-extrabold text-[#162A20] truncate">
                                                        {fr.displayName}
                                                    </p>
                                                    <p className="font-mono-tech text-[10px] text-[#5A655E]">
                                                        @{fr.username} ·{' '}
                                                        {fr.status === 'accepted'
                                                            ? 'Campfire Friend'
                                                            : fr.direction === 'incoming'
                                                            ? 'Incoming Request'
                                                            : 'Pending'}
                                                    </p>
                                                </div>
                                            </div>

                                            <div className="flex items-center gap-1.5 shrink-0">
                                                {fr.status === 'pending' &&
                                                    fr.direction === 'incoming' && (
                                                        <button
                                                            type="button"
                                                            onClick={() =>
                                                                handleAcceptFriend(fr.id)
                                                            }
                                                            className="px-2.5 py-1 rounded-full bg-[#234733] text-[#F4DE9B] font-mono-tech text-[10px] font-extrabold uppercase flex items-center gap-1 cursor-pointer"
                                                        >
                                                            <Check size={11} />
                                                            <span>Accept</span>
                                                        </button>
                                                    )}
                                                <button
                                                    type="button"
                                                    onClick={() => handleRemoveFriend(fr.id)}
                                                    aria-label="Remove friend"
                                                    className="w-6 h-6 rounded-full border border-[#162A20]/30 hover:bg-[#F5DFD8] text-[#C84B31] flex items-center justify-center cursor-pointer"
                                                >
                                                    <X size={11} />
                                                </button>
                                            </div>
                                        </div>
                                    ))
                                )}
                            </div>
                        </div>
                    </section>
                )}

                {/* 5. ACCOUNT & LEGAL SETTINGS CARD */}
                <section className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow p-5 sm:p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
                    <div className="flex items-center gap-3">
                        <div className="w-10 h-10 rounded-xl bg-[#EAE3D2] border-2 border-[#162A20] flex items-center justify-center shrink-0">
                            <Shield size={18} className="text-[#234733]" />
                        </div>
                        <div>
                            <h3 className="font-extrabold text-sm text-[#162A20]">
                                Field Pass &amp; Legal Info
                            </h3>
                            <p className="text-xs text-[#5A655E]">
                                Manage your Ranger session or review{' '}
                                <Link href="/privacy" className="text-[#C84B31] font-bold underline">
                                    Privacy Policy
                                </Link>{' '}
                                and{' '}
                                <Link href="/terms" className="text-[#C84B31] font-bold underline">
                                    Terms of Service
                                </Link>
                                .
                            </p>
                        </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-2.5">
                        {canUseDemoPreview && !isDemoUser && (
                            <button
                                onClick={signInAsDemoRanger}
                                className="tactile-btn px-4 py-2 rounded-full bg-[#E8B84B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider cursor-pointer"
                            >
                                Switch to Demo Ranger
                            </button>
                        )}
                        {user ? (
                            <button
                                onClick={() => signOut()}
                                className="tactile-btn px-4 py-2 rounded-full bg-[#F7F3E8] hover:bg-[#F5DFD8] text-[#C84B31] text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 cursor-pointer"
                            >
                                <LogOut size={13} />
                                <span>Sign Out</span>
                            </button>
                        ) : (
                            <button
                                onClick={() => setShowAuthModal(true)}
                                className="tactile-btn px-4 py-2 rounded-full bg-[#162A20] text-[#F4DE9B] text-xs font-extrabold uppercase tracking-wider cursor-pointer"
                            >
                                Sign In
                            </button>
                        )}
                    </div>
                </section>
            </div>

            {lightboxState && (
                <PolaroidLightbox
                    speciesInfo={lightboxState.speciesInfo}
                    entries={lightboxState.entries}
                    initialIndex={lightboxState.initialIndex}
                    parks={parks}
                    onClose={() => setLightboxState(null)}
                />
            )}

            <AuthModal
                isOpen={showAuthModal}
                onClose={() => setShowAuthModal(false)}
                onSuccess={() => setShowAuthModal(false)}
            />

            <FieldFooter />
        </main>
    );
}
