'use client';

import { createContext, useContext, useState, useEffect, ReactNode } from 'react';
import axios from 'axios';
import { supabase } from '@/lib/supabase';
import { User } from '@supabase/supabase-js';
import {
    DEMO_RANGER_USER,
    DEMO_STORAGE_KEY,
    buildDemoObservations,
    isLocalPreviewHost,
} from '@/lib/demoRanger';

// --- TYPES ---
export interface AnimalEntry {
    id: string;
    name: string;
    timestamp: Date;
    imageUrl?: string;
    verified?: boolean;
    confidence?: number;
    taxonId?: number;
    lat?: number;
    lng?: number;
    isLocked?: boolean;
    candidates?: string[];
    isStumped?: boolean;
}

export interface SpeciesInfo {
    name: string;
    scientific_name?: string;
    description?: string;
    origin?: string;
    category: "Native" | "Introduced" | "Domestic";
    iucn?: string;
    ecosystem?: string;
    ecosystems?: string[];
    encounter_tier?: string;
    peak_season?: string;
    activity_window?: string;
    zone?: string;
    diet?: string;
    weight_label?: string;
    social?: string;
    scale_axis?: 'height' | 'length';
    scale_ft?: number;
    scale_label?: string;
    scale_ref?: string;
    sil_bbox?: [number, number, number];
    tile_scale?: number;
    fun_facts?: string[];
    hotspots?: string[];
    taxonomy?: {
        kingdom?: string;
        phylum?: string;
        class?: string;
        order?: string;
        family?: string;
        genus?: string;
        species?: string;
        taxon_id?: number;
    };
}

interface AppContextType {
    user: User | null;
    isDemoUser: boolean;
    canUseDemoPreview: boolean;
    signInAsDemoRanger: () => void;
    signOut: () => Promise<void>;
    allSpecies: SpeciesInfo[];
    anidex: AnimalEntry[];
    setAnidex: (entries: AnimalEntry[] | ((prev: AnimalEntry[]) => AnimalEntry[])) => void;
    isUnlocked: (name: string) => boolean;
    getStaticInfo: (name: string) => SpeciesInfo | undefined;
    location: { lat: number; lng: number } | null;
    setLocation: (loc: { lat: number; lng: number } | null) => void;
}

const AppContext = createContext<AppContextType | null>(null);

export function AppProvider({ children }: { children: ReactNode }) {
    const [user, setUser] = useState<User | null>(null);
    const [isDemoUser, setIsDemoUser] = useState(false);
    const [canUseDemoPreview, setCanUseDemoPreview] = useState(false);
    const [allSpecies, setAllSpecies] = useState<SpeciesInfo[]>([]);
    const [anidex, setAnidex] = useState<AnimalEntry[]>([]);
    const [location, setLocation] = useState<{ lat: number; lng: number } | null>(null);

    // Load species data from static JSON (no backend dependency)
    useEffect(() => {
        const fetchSpecies = async () => {
            try {
                const res = await fetch('/species_config.json');
                const data = await res.json();
                setAllSpecies(data);
            } catch (e) {
                console.error('Failed to load species:', e);
            }
        };
        fetchSpecies();
    }, []);

    // Track auth state (+ localhost-only Demo Ranger preview mode)
    useEffect(() => {
        const localPreview = isLocalPreviewHost();
        setCanUseDemoPreview(localPreview);

        const activateDemoIfRequested = () => {
            if (!localPreview) return false;
            const params = new URLSearchParams(window.location.search);
            const wantsDemo =
                params.get('demo') === '1' ||
                localStorage.getItem(DEMO_STORAGE_KEY) === '1';
            if (wantsDemo) {
                localStorage.setItem(DEMO_STORAGE_KEY, '1');
                setIsDemoUser(true);
                setUser(DEMO_RANGER_USER);
                setAnidex(buildDemoObservations());
                return true;
            }
            return false;
        };

        supabase.auth.getSession().then(({ data: { session } }) => {
            if (session?.user) {
                if (localPreview) localStorage.removeItem(DEMO_STORAGE_KEY);
                setIsDemoUser(false);
                setUser(session.user);
                loadUserObservations(session.user.id);
            } else {
                activateDemoIfRequested();
            }
        });

        const { data: { subscription } } = supabase.auth.onAuthStateChange((_event, session) => {
            if (session?.user) {
                if (isLocalPreviewHost()) localStorage.removeItem(DEMO_STORAGE_KEY);
                setIsDemoUser(false);
                setUser(session.user);
                loadUserObservations(session.user.id);
            } else if (
                !isLocalPreviewHost() ||
                localStorage.getItem(DEMO_STORAGE_KEY) !== '1'
            ) {
                setIsDemoUser(false);
                setUser(null);
                setAnidex([]);
            }
        });
        return () => subscription.unsubscribe();
    }, []);

    const signInAsDemoRanger = () => {
        if (!isLocalPreviewHost()) return;
        localStorage.setItem(DEMO_STORAGE_KEY, '1');
        setIsDemoUser(true);
        setUser(DEMO_RANGER_USER);
        setAnidex(buildDemoObservations());
    };

    const signOut = async () => {
        if (typeof window !== 'undefined') {
            localStorage.removeItem(DEMO_STORAGE_KEY);
        }
        setIsDemoUser(false);
        await supabase.auth.signOut();
        setUser(null);
        setAnidex([]);
    };

    // Load user observations from Supabase
    const loadUserObservations = async (userId: string) => {
        const { data, error } = await supabase
            .from('observations')
            .select('*')
            .eq('user_id', userId)
            .order('created_at', { ascending: false });

        if (!error && data) {
            const speciesTaxonIds: Record<string, number> = {};

            for (const obs of data) {
                if (!speciesTaxonIds[obs.species]) {
                    try {
                        const taxRes = await axios.get(`https://api.inaturalist.org/v1/taxa?q=${obs.species}&per_page=1`);
                        if (taxRes.data.results.length > 0) {
                            speciesTaxonIds[obs.species] = taxRes.data.results[0].id;
                        }
                    } catch (e) {
                        speciesTaxonIds[obs.species] = 0;
                    }
                }
            }

            const entries: AnimalEntry[] = data.map((obs: any) => ({
                id: obs.id,
                name: obs.species,
                timestamp: new Date(obs.observed_at),
                imageUrl: obs.image_url,
                verified: true,
                confidence: obs.confidence,
                taxonId: speciesTaxonIds[obs.species] || 0,
                lat: obs.latitude,
                lng: obs.longitude,
                isLocked: false,
            }));
            setAnidex(entries);
        }
    };

    // Get location on mount
    useEffect(() => {
        navigator.geolocation.getCurrentPosition(
            (pos) => setLocation({ lat: pos.coords.latitude, lng: pos.coords.longitude }),
            () => console.log('GPS unavailable'),
            { timeout: 10000 }
        );
    }, []);

    const isUnlocked = (name: string) => anidex.some(e => e.name === name && !e.isLocked);
    const getStaticInfo = (name: string) => allSpecies.find(s => s.name === name);

    return (
        <AppContext.Provider value={{
            user,
            isDemoUser,
            canUseDemoPreview,
            signInAsDemoRanger,
            signOut,
            allSpecies,
            anidex,
            setAnidex,
            isUnlocked,
            getStaticInfo,
            location,
            setLocation,
        }}>
            {children}
        </AppContext.Provider>
    );
}

export function useApp() {
    const context = useContext(AppContext);
    if (!context) throw new Error('useApp must be used within AppProvider');
    return context;
}
