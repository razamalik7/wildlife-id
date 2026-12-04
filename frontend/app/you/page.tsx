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
} from 'lucide-react';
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

    useEffect(() => {
        fetch('/parks.json')
            .then((r) => r.json())
            .then((data: ParkRecord[]) => setParks(data))
            .catch(() => {});
    }, []);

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
                            href="/"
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

                {/* 4. ACCOUNT & LEGAL SETTINGS CARD */}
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
