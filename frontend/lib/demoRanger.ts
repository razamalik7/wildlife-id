import { User } from '@supabase/supabase-js';
import type { AnimalEntry } from '@/lib/AppContext';
import { speciesIconUrl } from '@/lib/species';

export const DEMO_STORAGE_KEY = 'rustle_demo_ranger';

export function isLocalPreviewHost(): boolean {
    return (
        typeof window !== 'undefined' &&
        (window.location.hostname === 'localhost' ||
            window.location.hostname === '127.0.0.1')
    );
}

export const DEMO_RANGER_USER: User = {
    id: 'demo-ranger-local',
    email: 'ranger.demo@rustle.life',
    app_metadata: {},
    user_metadata: {
        full_name: 'Demo Ranger',
    },
    aud: 'authenticated',
    created_at: '2026-01-15T12:00:00.000Z',
};

interface DemoSeed {
    id: string;
    name: string;
    lat: number;
    lng: number;
    observedAt: string;
    confidence: number;
}

const DEMO_SEEDS: DemoSeed[] = [
    {
        id: 'demo-obs-1',
        name: 'American Black Bear',
        lat: 35.6118,
        lng: -83.4895,
        observedAt: '2026-06-14T07:22:00Z',
        confidence: 0.97,
    },
    {
        id: 'demo-obs-2',
        name: 'American Black Bear',
        lat: 44.428,
        lng: -110.5885,
        observedAt: '2026-08-03T18:45:00Z',
        confidence: 0.95,
    },
    {
        id: 'demo-obs-3',
        name: 'American Black Bear',
        lat: 37.8651,
        lng: -119.5383,
        observedAt: '2026-09-19T16:10:00Z',
        confidence: 0.94,
    },
    {
        id: 'demo-obs-4',
        name: 'American Black Bear',
        lat: 38.528,
        lng: -78.4352,
        observedAt: '2026-05-09T06:40:00Z',
        confidence: 0.96,
    },
    {
        id: 'demo-obs-5',
        name: 'Wolverine',
        lat: 48.7596,
        lng: -113.787,
        observedAt: '2026-07-22T06:15:00Z',
        confidence: 0.92,
    },
    {
        id: 'demo-obs-6',
        name: 'American Flamingo',
        lat: 25.2866,
        lng: -80.8987,
        observedAt: '2026-02-11T08:30:00Z',
        confidence: 0.98,
    },
    {
        id: 'demo-obs-7',
        name: 'Polar Bear',
        lat: 58.7684,
        lng: -94.165,
        observedAt: '2026-10-28T10:05:00Z',
        confidence: 0.96,
    },
    {
        id: 'demo-obs-8',
        name: 'Mountain Lion',
        lat: 37.2982,
        lng: -113.0263,
        observedAt: '2026-04-18T19:35:00Z',
        confidence: 0.91,
    },
    {
        id: 'demo-obs-9',
        name: 'American Alligator',
        lat: 25.388,
        lng: -80.608,
        observedAt: '2026-03-21T14:20:00Z',
        confidence: 0.99,
    },
    {
        id: 'demo-obs-10',
        name: 'American Bison',
        lat: 44.65,
        lng: -110.5,
        observedAt: '2026-07-04T17:15:00Z',
        confidence: 0.98,
    },
    {
        id: 'demo-obs-11',
        name: 'Moose',
        lat: 43.7904,
        lng: -110.6818,
        observedAt: '2026-06-28T06:50:00Z',
        confidence: 0.96,
    },
    {
        id: 'demo-obs-12',
        name: 'North American River Otter',
        lat: 47.8021,
        lng: -123.6044,
        observedAt: '2026-05-27T09:15:00Z',
        confidence: 0.95,
    },
    {
        id: 'demo-obs-13',
        name: 'Bald Eagle',
        lat: 47.815,
        lng: -123.59,
        observedAt: '2026-05-27T11:20:00Z',
        confidence: 0.98,
    },
    {
        id: 'demo-obs-14',
        name: 'Eastern Gray Squirrel',
        lat: 35.687,
        lng: -83.535,
        observedAt: '2026-06-15T11:10:00Z',
        confidence: 0.99,
    },
    {
        id: 'demo-obs-15',
        name: 'Northern Cardinal',
        lat: 38.532,
        lng: -78.431,
        observedAt: '2026-05-10T08:05:00Z',
        confidence: 0.98,
    },
];

export function buildDemoObservations(): AnimalEntry[] {
    return DEMO_SEEDS.map((seed) => ({
        id: seed.id,
        name: seed.name,
        timestamp: new Date(seed.observedAt),
        imageUrl: speciesIconUrl(seed.name),
        verified: true,
        confidence: seed.confidence,
        lat: seed.lat,
        lng: seed.lng,
        isLocked: false,
    }));
}
