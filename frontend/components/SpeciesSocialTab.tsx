'use client';

import { useState, useEffect, useMemo } from 'react';
import {
    ThumbsUp,
    MoreHorizontal,
    Flag,
    MapPin,
    Sparkles,
    Users,
    CheckCircle,
    X,
} from 'lucide-react';
import { supabase } from '@/lib/supabase';
import { useApp, SpeciesInfo } from '@/lib/AppContext';
import { formatLocationStamp, ParkRecord } from '@/lib/ecosystems';
import { speciesIconUrl } from '@/lib/species';

export type StampReactionType = 'great_shot' | 'rare_find' | 'bucket_list';

const STAMP_LABELS: Array<{ id: StampReactionType; label: string }> = [
    { id: 'great_shot', label: 'Great Shot' },
    { id: 'rare_find', label: 'Rare Find' },
    { id: 'bucket_list', label: 'Bucket List' },
];

export interface SocialSightingItem {
    id: string;
    userId: string;
    username: string;
    displayName: string;
    avatarPika: string;
    species: string;
    imageUrl?: string;
    observedAt: string;
    lat?: number;
    lng?: number;
    confidence?: number;
    note?: string;
    isFriend: boolean;
    confirmCount: number;
    confirmedByMe: boolean;
    reactions: Record<StampReactionType, { count: number; byMe: boolean }>;
    isDemo?: boolean;
}

const DEMO_RANGER_PROFILES = [
    {
        userId: 'demo-friend-maya',
        username: 'trail_maya',
        displayName: 'Maya R.',
        avatarPika: 'pika-face-excited.png',
        isFriend: true,
        lat: 35.6118,
        lng: -83.4895,
        daysAgo: 4,
        note: 'Spotted right at dawn along the creek mist!',
    },
    {
        userId: 'demo-friend-leo',
        username: 'alpine_leo',
        displayName: 'Leo K.',
        avatarPika: 'pika-face-curious.png',
        isFriend: true,
        lat: 44.428,
        lng: -110.5885,
        daysAgo: 11,
        note: 'Stayed well back on the ridge boardwalk.',
    },
    {
        userId: 'demo-ranger-sam',
        username: 'pika_sam',
        displayName: 'Sam W.',
        avatarPika: 'pika-face-friendly.png',
        isFriend: false,
        lat: 48.7596,
        lng: -113.787,
        daysAgo: 19,
        note: 'Clean light after the afternoon shower.',
    },
];

const DEMO_SOCIAL_KEY = 'rustle_demo_social_v1';
export const DEMO_CHALLENGES_KEY = 'rustle_demo_id_challenges';

interface DemoSocialStore {
    confirms: Record<string, boolean>;
    reactions: Record<string, Record<StampReactionType, boolean>>;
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

interface SpeciesSocialTabProps {
    speciesInfo: SpeciesInfo;
    parks: ParkRecord[];
}

export default function SpeciesSocialTab({
    speciesInfo,
    parks,
}: SpeciesSocialTabProps) {
    const { user, isDemoUser, allSpecies } = useApp();
    const speciesName = speciesInfo.name;

    const [sightings, setSightings] = useState<SocialSightingItem[]>([]);
    const [loading, setLoading] = useState(true);
    const [feedFilter, setFeedFilter] = useState<'all' | 'friends'>('all');
    const [openMenuId, setOpenMenuId] = useState<string | null>(null);
    const [challengeTarget, setChallengeTarget] = useState<SocialSightingItem | null>(null);
    const [suggestedSpecies, setSuggestedSpecies] = useState('');
    const [challengeNote, setChallengeNote] = useState('');
    const [submittingChallenge, setSubmittingChallenge] = useState(false);
    const [challengeBanner, setChallengeBanner] = useState<string | null>(null);

    const candidateSpeciesOptions = useMemo(() => {
        const names = allSpecies
            .map((s) => s.name)
            .filter((n) => n !== speciesName)
            .sort((a, b) => a.localeCompare(b));
        return [...names, 'Other / Not in Deck'];
    }, [allSpecies, speciesName]);

    useEffect(() => {
        let cancelled = false;

        async function loadCommunitySightings() {
            setLoading(true);

            if (isDemoUser) {
                const store = readDemoSocial();
                const now = Date.now();
                const demoItems: SocialSightingItem[] = DEMO_RANGER_PROFILES.map((p, idx) => {
                    const obsId = `demo-social-${speciesName.toLowerCase().replace(/[^a-z0-9]+/g, '_')}-${idx + 1}`;
                    const baseConfirm = 2 + idx;
                    const myConfirm = Boolean(store.confirms[obsId]);
                    const myReacts = store.reactions[obsId] || {
                        great_shot: false,
                        rare_find: false,
                        bucket_list: false,
                    };
                    return {
                        id: obsId,
                        userId: p.userId,
                        username: p.username,
                        displayName: p.displayName,
                        avatarPika: p.avatarPika,
                        species: speciesName,
                        imageUrl: speciesIconUrl(speciesName),
                        observedAt: new Date(now - p.daysAgo * 86400_000).toISOString(),
                        lat: p.lat,
                        lng: p.lng,
                        confidence: 0.94 - idx * 0.02,
                        note: p.note,
                        isFriend: p.isFriend,
                        confirmCount: baseConfirm + (myConfirm ? 1 : 0),
                        confirmedByMe: myConfirm,
                        reactions: {
                            great_shot: { count: (idx === 0 ? 2 : 1) + (myReacts.great_shot ? 1 : 0), byMe: Boolean(myReacts.great_shot) },
                            rare_find: { count: (idx === 1 ? 2 : 0) + (myReacts.rare_find ? 1 : 0), byMe: Boolean(myReacts.rare_find) },
                            bucket_list: { count: (idx === 2 ? 1 : 0) + (myReacts.bucket_list ? 1 : 0), byMe: Boolean(myReacts.bucket_list) },
                        },
                        isDemo: true,
                    };
                });
                if (!cancelled) {
                    setSightings(demoItems);
                    setLoading(false);
                }
                return;
            }

            try {
                // Fetch friends list for current signed-in user (best-effort)
                const friendIds = new Set<string>();
                if (user) {
                    const { data: fRows } = await supabase
                        .from('friendships')
                        .select('requester_id, addressee_id, status')
                        .eq('status', 'accepted')
                        .or(`requester_id.eq.${user.id},addressee_id.eq.${user.id}`);
                    for (const row of fRows || []) {
                        friendIds.add(
                            row.requester_id === user.id ? row.addressee_id : row.requester_id
                        );
                    }
                }

                // Fetch observations matching this species
                const { data: obsRows, error: obsErr } = await supabase
                    .from('observations')
                    .select('id, user_id, image_url, species, confidence, latitude, longitude, observed_at, created_at, note, visibility')
                    .eq('species', speciesName)
                    .order('created_at', { ascending: false })
                    .limit(18);

                if (obsErr || !obsRows) {
                    if (!cancelled) {
                        setSightings([]);
                        setLoading(false);
                    }
                    return;
                }

                const obsIds = obsRows.map((r: any) => r.id);
                const userIds = Array.from(
                    new Set(obsRows.map((r: any) => r.user_id).filter(Boolean))
                );

                const [profilesRes, confirmsRes, reactionsRes] = await Promise.all([
                    userIds.length > 0
                        ? supabase
                              .from('profiles')
                              .select('id, username, display_name, avatar_pika')
                              .in('id', userIds)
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

                const profileMap = new Map<string, any>();
                for (const p of profilesRes.data || []) {
                    profileMap.set(p.id, p);
                }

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

                const reactCounts = new Map<string, Record<StampReactionType, { count: number; byMe: boolean }>>();
                for (const r of reactionsRes.data || []) {
                    const existing = reactCounts.get(r.observation_id) || {
                        great_shot: { count: 0, byMe: false },
                        rare_find: { count: 0, byMe: false },
                        bucket_list: { count: 0, byMe: false },
                    };
                    const st = r.stamp_type as StampReactionType;
                    if (existing[st]) {
                        existing[st].count += 1;
                        if (user && r.user_id === user.id) {
                            existing[st].byMe = true;
                        }
                    }
                    reactCounts.set(r.observation_id, existing);
                }

                const built: SocialSightingItem[] = obsRows.map((o: any) => {
                    const prof = profileMap.get(o.user_id);
                    const fallbackHandle = o.user_id ? `ranger_${String(o.user_id).slice(0, 5)}` : 'ranger';
                    return {
                        id: o.id,
                        userId: o.user_id,
                        username: prof?.username || fallbackHandle,
                        displayName: prof?.display_name || prof?.username || 'Field Ranger',
                        avatarPika: prof?.avatar_pika || 'pika-face-friendly.png',
                        species: o.species,
                        imageUrl: o.image_url,
                        observedAt: o.observed_at || o.created_at,
                        lat: o.latitude,
                        lng: o.longitude,
                        confidence: o.confidence,
                        note: o.note,
                        isFriend: Boolean(user && friendIds.has(o.user_id)),
                        confirmCount: confirmCounts.get(o.id) || 0,
                        confirmedByMe: myConfirms.has(o.id),
                        reactions: reactCounts.get(o.id) || {
                            great_shot: { count: 0, byMe: false },
                            rare_find: { count: 0, byMe: false },
                            bucket_list: { count: 0, byMe: false },
                        },
                    };
                });

                if (!cancelled) {
                    setSightings(built);
                    setLoading(false);
                }
            } catch {
                if (!cancelled) {
                    setSightings([]);
                    setLoading(false);
                }
            }
        }

        loadCommunitySightings();
        return () => {
            cancelled = true;
        };
    }, [speciesName, user?.id, isDemoUser]);

    const handleToggleConfirm = async (item: SocialSightingItem) => {
        if (!user) {
            setChallengeBanner('Sign in with your Field Pass to confirm or stamp sightings.');
            return;
        }
        const nextConfirmed = !item.confirmedByMe;

        // Optimistic update
        setSightings((prev) =>
            prev.map((s) =>
                s.id === item.id
                    ? {
                          ...s,
                          confirmedByMe: nextConfirmed,
                          confirmCount: Math.max(0, s.confirmCount + (nextConfirmed ? 1 : -1)),
                      }
                    : s
            )
        );

        if (item.isDemo || isDemoUser) {
            const store = readDemoSocial();
            store.confirms[item.id] = nextConfirmed;
            writeDemoSocial(store);
            return;
        }

        if (nextConfirmed) {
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
    };

    const handleToggleReaction = async (
        item: SocialSightingItem,
        stamp: StampReactionType
    ) => {
        if (!user) {
            setChallengeBanner('Sign in with your Field Pass to leave reaction stamps.');
            return;
        }
        const nextByMe = !item.reactions[stamp].byMe;

        setSightings((prev) =>
            prev.map((s) =>
                s.id === item.id
                    ? {
                          ...s,
                          reactions: {
                              ...s.reactions,
                              [stamp]: {
                                  byMe: nextByMe,
                                  count: Math.max(
                                      0,
                                      s.reactions[stamp].count + (nextByMe ? 1 : -1)
                                  ),
                              },
                          },
                      }
                    : s
            )
        );

        if (item.isDemo || isDemoUser) {
            const store = readDemoSocial();
            if (!store.reactions[item.id]) {
                store.reactions[item.id] = {
                    great_shot: false,
                    rare_find: false,
                    bucket_list: false,
                };
            }
            store.reactions[item.id][stamp] = nextByMe;
            writeDemoSocial(store);
            return;
        }

        if (nextByMe) {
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
    };

    const handleSubmitChallenge = async (e: React.FormEvent) => {
        e.preventDefault();
        if (!challengeTarget || !suggestedSpecies) return;
        setSubmittingChallenge(true);

        const noteClean = challengeNote.trim();
        try {
            if (challengeTarget.isDemo || isDemoUser || !user) {
                const raw = localStorage.getItem(DEMO_CHALLENGES_KEY);
                const list = raw ? JSON.parse(raw) : [];
                list.unshift({
                    id: `demo-chal-${Date.now()}`,
                    observation_id: challengeTarget.id,
                    current_species: challengeTarget.species,
                    suggested_species: suggestedSpecies,
                    note: noteClean || null,
                    reporter_handle: user?.email || 'demo_ranger',
                    status: 'open',
                    created_at: new Date().toISOString(),
                });
                localStorage.setItem(DEMO_CHALLENGES_KEY, JSON.stringify(list));
            } else {
                await supabase.from('id_challenges').insert({
                    observation_id: challengeTarget.id,
                    reporter_id: user.id,
                    suggested_species: suggestedSpecies,
                    note: noteClean || null,
                });
            }

            setChallengeBanner(
                `Sent privately to Rustle reviewers (${suggestedSpecies}). Never shown publicly!`
            );
            setChallengeTarget(null);
            setSuggestedSpecies('');
            setChallengeNote('');
        } finally {
            setSubmittingChallenge(false);
        }
    };

    const visibleSightings =
        feedFilter === 'friends'
            ? sightings.filter((s) => s.isFriend || (user && s.userId === user.id))
            : sightings;

    return (
        <div className="p-5 sm:p-6 bg-[#FBF8F1] space-y-4">
            {/* Header + Filter Controls */}
            <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                    <h3 className="font-editorial text-2xl text-[#162A20] flex items-center gap-2">
                        <Users size={20} className="text-[#C84B31]" />
                        <span>Campfire Sightings · {speciesName}</span>
                    </h3>
                    <p className="font-mono-tech text-[10px] font-bold text-[#5A655E] mt-0.5">
                        Preset stamps &amp; loose 👍 ID confirms only · Use ⋯ to privately suggest another ID
                    </p>
                </div>

                <div className="flex items-center gap-1.5">
                    {(['all', 'friends'] as const).map((tab) => (
                        <button
                            key={tab}
                            type="button"
                            onClick={() => setFeedFilter(tab)}
                            className={`px-3 py-1 rounded-full border-2 border-[#162A20] font-mono-tech text-[10px] font-extrabold uppercase tracking-wider cursor-pointer ${
                                feedFilter === tab
                                    ? 'bg-[#162A20] text-[#F4DE9B]'
                                    : 'bg-[#F7F3E8] text-[#162A20] hover:bg-[#F4DE9B]'
                            }`}
                        >
                            {tab === 'all' ? 'All Rangers' : 'Friends'}
                        </button>
                    ))}
                </div>
            </div>

            {challengeBanner && (
                <div className="bg-[#E6EFEA] border-2 border-[#234733] text-[#162A20] px-4 py-2.5 rounded-xl text-xs font-bold flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5">
                        <CheckCircle size={14} className="text-[#234733] shrink-0" />
                        <span>{challengeBanner}</span>
                    </span>
                    <button
                        type="button"
                        onClick={() => setChallengeBanner(null)}
                        className="text-[#5A655E] hover:text-[#162A20] cursor-pointer"
                    >
                        <X size={14} />
                    </button>
                </div>
            )}

            {loading ? (
                <div className="py-8 text-center font-mono-tech text-xs font-bold text-[#5A655E]">
                    Checking Campfire logbook...
                </div>
            ) : visibleSightings.length === 0 ? (
                <div className="bg-[#F7F3E8] rounded-2xl border-2 border-dashed border-[#162A20]/30 p-6 flex flex-col sm:flex-row items-center gap-4">
                    <img
                        src="/mascot/pika-calling.png"
                        alt="Calling Pika"
                        className="w-16 h-16 object-contain shrink-0"
                    />
                    <div className="text-center sm:text-left">
                        <p className="font-editorial text-xl text-[#162A20]">
                            No {feedFilter === 'friends' ? 'Friend' : 'Community'} Sightings Yet
                        </p>
                        <p className="text-xs text-[#5A655E] mt-0.5">
                            {feedFilter === 'friends'
                                ? 'Add friends on your You page or switch to All Rangers to see nearby community Polaroids.'
                                : `Be the first Ranger to post a public ${speciesName} capture!`}
                        </p>
                    </div>
                </div>
            ) : (
                <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                    {visibleSightings.map((item) => {
                        const placeStamp = formatLocationStamp(item.lat, item.lng, parks);
                        return (
                            <div
                                key={item.id}
                                className="bg-[#F7F3E8] rounded-2xl border-2 border-[#162A20] tactile-shadow-sm p-3 flex flex-col justify-between gap-2.5 relative"
                            >
                                {/* Ranger Header + Three-Dots Menu */}
                                <div className="flex items-center justify-between gap-2">
                                    <div className="flex items-center gap-2 min-w-0">
                                        <div className="w-8 h-8 rounded-full bg-[#F4DE9B] border border-[#162A20] p-0.5 shrink-0">
                                            <img
                                                src={`/mascot/${item.avatarPika}`}
                                                alt={item.displayName}
                                                className="w-full h-full object-contain"
                                            />
                                        </div>
                                        <div className="min-w-0">
                                            <p className="text-xs font-extrabold text-[#162A20] truncate leading-tight">
                                                {item.displayName}{' '}
                                                <span className="font-mono-tech text-[10px] font-bold text-[#5A655E]">
                                                    @{item.username}
                                                </span>
                                            </p>
                                            <p className="font-mono-tech text-[9px] font-bold text-[#C84B31] truncate flex items-center gap-1">
                                                <MapPin size={9} />
                                                <span>{placeStamp}</span>
                                            </p>
                                        </div>
                                    </div>

                                    {/* Tucked Three-Dots Menu -> Suggest / Challenge ID */}
                                    <div className="relative shrink-0">
                                        <button
                                            type="button"
                                            onClick={() =>
                                                setOpenMenuId(openMenuId === item.id ? null : item.id)
                                            }
                                            aria-label="Sighting options"
                                            className="w-7 h-7 rounded-full border border-[#162A20]/35 bg-[#FBF8F1] hover:bg-[#F4DE9B] flex items-center justify-center text-[#162A20] cursor-pointer"
                                        >
                                            <MoreHorizontal size={14} />
                                        </button>

                                        {openMenuId === item.id && (
                                            <>
                                                <div
                                                    className="fixed inset-0 z-20"
                                                    onClick={() => setOpenMenuId(null)}
                                                />
                                                <div className="absolute right-0 mt-1 w-48 bg-[#FBF8F1] border-2 border-[#162A20] rounded-xl tactile-shadow z-30 overflow-hidden">
                                                    <button
                                                        type="button"
                                                        onClick={() => {
                                                            setOpenMenuId(null);
                                                            if (!user) {
                                                                setChallengeBanner(
                                                                    'Sign in to submit a private ID suggestion.'
                                                                );
                                                                return;
                                                            }
                                                            setSuggestedSpecies(
                                                                candidateSpeciesOptions[0] || ''
                                                            );
                                                            setChallengeNote('');
                                                            setChallengeTarget(item);
                                                        }}
                                                        className="w-full px-3 py-2 text-left text-[11px] font-extrabold text-[#C84B31] hover:bg-[#F4DE9B]/50 flex items-center gap-1.5 cursor-pointer"
                                                    >
                                                        <Flag size={12} />
                                                        <span>Suggest / Challenge ID</span>
                                                    </button>
                                                </div>
                                            </>
                                        )}
                                    </div>
                                </div>

                                {/* Sighting Photo */}
                                <div className="h-36 rounded-xl border border-[#162A20] bg-[#EAE3D2] overflow-hidden relative">
                                    <img
                                        src={item.imageUrl || speciesIconUrl(speciesName)}
                                        alt={`${item.displayName}'s ${speciesName}`}
                                        className="w-full h-full object-cover"
                                    />
                                    <span className="absolute bottom-1.5 right-1.5 px-2 py-0.5 rounded bg-[#162A20]/80 text-[#F4DE9B] font-mono-tech text-[9px] font-bold">
                                        {new Date(item.observedAt).toLocaleDateString(undefined, {
                                            month: 'short',
                                            day: 'numeric',
                                        })}
                                    </span>
                                </div>

                                {item.note && (
                                    <p className="text-[11px] italic text-[#162A20]/85 line-clamp-2">
                                        &ldquo;{item.note}&rdquo;
                                    </p>
                                )}

                                {/* Primary Confirm ID + Preset Ink-Stamp Chips */}
                                <div className="space-y-1.5 pt-1 border-t border-[#162A20]/15">
                                    <button
                                        type="button"
                                        onClick={() => handleToggleConfirm(item)}
                                        className={`w-full py-1.5 px-3 rounded-full border font-mono-tech text-[10px] font-extrabold uppercase tracking-wider flex items-center justify-center gap-1.5 cursor-pointer transition-colors ${
                                            item.confirmedByMe
                                                ? 'bg-[#234733] text-[#F4DE9B] border-[#162A20]'
                                                : 'bg-[#FBF8F1] hover:bg-[#F4DE9B] text-[#162A20] border-[#162A20]'
                                        }`}
                                    >
                                        <ThumbsUp size={11} />
                                        <span>
                                            {item.confirmedByMe ? 'Confirmed ID' : 'Confirm ID'} ·{' '}
                                            {item.confirmCount}
                                        </span>
                                    </button>

                                    <div className="flex flex-wrap gap-1">
                                        {STAMP_LABELS.map((st) => {
                                            const r = item.reactions[st.id];
                                            return (
                                                <button
                                                    key={st.id}
                                                    type="button"
                                                    onClick={() => handleToggleReaction(item, st.id)}
                                                    className={`flex-1 py-1 px-1.5 rounded-lg border font-mono-tech text-[9px] font-extrabold cursor-pointer transition-colors ${
                                                        r.byMe
                                                            ? 'bg-[#E8B84B] text-[#162A20] border-[#162A20]'
                                                            : 'bg-[#FBF8F1] hover:bg-[#EAE3D2] text-[#5A655E] border-[#162A20]/30'
                                                    }`}
                                                >
                                                    {st.label}
                                                    {r.count > 0 ? ` ${r.count}` : ''}
                                                </button>
                                            );
                                        })}
                                    </div>
                                </div>
                            </div>
                        );
                    })}
                </div>
            )}

            {/* Private ID Suggestion / Challenge Modal */}
            {challengeTarget && (
                <div
                    className="fixed inset-0 z-[1800] bg-[#162A20]/80 backdrop-blur-xs flex items-center justify-center p-4"
                    onClick={() => setChallengeTarget(null)}
                >
                    <form
                        onSubmit={handleSubmitChallenge}
                        onClick={(e) => e.stopPropagation()}
                        className="bg-[#FBF8F1] border-2 border-[#162A20] rounded-2xl tactile-shadow-lg max-w-md w-full p-6 space-y-4"
                    >
                        <div className="flex items-start justify-between gap-2 pb-2 border-b-2 border-[#162A20]/15">
                            <div>
                                <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] flex items-center gap-1">
                                    <Sparkles size={11} />
                                    <span>PRIVATE REVIEW QUEUE</span>
                                </span>
                                <h4 className="font-editorial text-2xl text-[#162A20] leading-none mt-1">
                                    Suggest Another Species ID
                                </h4>
                            </div>
                            <button
                                type="button"
                                onClick={() => setChallengeTarget(null)}
                                className="w-7 h-7 rounded-full border-2 border-[#162A20] bg-[#F7F3E8] font-bold flex items-center justify-center cursor-pointer"
                            >
                                ✕
                            </button>
                        </div>

                        <p className="text-xs text-[#5A655E]">
                            Currently tagged as{' '}
                            <span className="font-extrabold text-[#162A20]">
                                {challengeTarget.species}
                            </span>{' '}
                            by @{challengeTarget.username}. Your note goes privately to Rustle
                            reviewers and OOGWAY training—never posted publicly.
                        </p>

                        <div>
                            <label className="block font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#162A20] mb-1">
                                Suggested Species
                            </label>
                            <select
                                value={suggestedSpecies}
                                onChange={(e) => setSuggestedSpecies(e.target.value)}
                                required
                                className="w-full px-3 py-2 bg-[#F7F3E8] border-2 border-[#162A20] rounded-xl text-xs font-bold text-[#162A20] focus:outline-none focus:bg-white"
                            >
                                {candidateSpeciesOptions.map((opt) => (
                                    <option key={opt} value={opt}>
                                        {opt}
                                    </option>
                                ))}
                            </select>
                        </div>

                        <div>
                            <label className="block font-mono-tech text-[10px] font-extrabold uppercase tracking-wider text-[#162A20] mb-1">
                                Private Note to Rustle (Optional)
                            </label>
                            <textarea
                                rows={2}
                                value={challengeNote}
                                onChange={(e) => setChallengeNote(e.target.value)}
                                placeholder="e.g., Rounded ears and tail stripe look more like Coyote..."
                                className="w-full px-3 py-2 bg-[#F7F3E8] border-2 border-[#162A20] rounded-xl text-xs font-semibold text-[#162A20] focus:outline-none focus:bg-white resize-none"
                            />
                        </div>

                        <div className="flex justify-end gap-2 pt-1">
                            <button
                                type="button"
                                onClick={() => setChallengeTarget(null)}
                                className="px-4 py-2 rounded-full border-2 border-[#162A20] bg-[#F7F3E8] text-xs font-extrabold uppercase tracking-wider cursor-pointer"
                            >
                                Cancel
                            </button>
                            <button
                                type="submit"
                                disabled={submittingChallenge || !suggestedSpecies}
                                className="tactile-btn px-5 py-2 rounded-full bg-[#C84B31] text-[#FBF8F1] text-xs font-extrabold uppercase tracking-wider cursor-pointer disabled:opacity-50"
                            >
                                {submittingChallenge ? 'Sending...' : 'Send to Reviewers'}
                            </button>
                        </div>
                    </form>
                </div>
            )}
        </div>
    );
}
