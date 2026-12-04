import { AnimalEntry } from '@/lib/AppContext';
import { findNearestPark, ParkRecord } from '@/lib/ecosystems';

export interface MasteryStamp {
    id: 'first_ink' | 'multi_season' | 'three_months' | 'three_places';
    label: string;
    progressText: string;
    earned: boolean;
}

export interface SpeciesMastery {
    unlocked: boolean;
    distinctMonths: number;
    distinctSeasons: number;
    distinctPlaces: number;
    stamps: MasteryStamp[];
    earnedCount: number;
    isMastered: boolean;
}

function getMeteorologicalSeason(monthIndex: number): string {
    if (monthIndex >= 2 && monthIndex <= 4) return 'Spring';
    if (monthIndex >= 5 && monthIndex <= 7) return 'Summer';
    if (monthIndex >= 8 && monthIndex <= 10) return 'Autumn';
    return 'Winter';
}

export function computeSpeciesMastery(
    entries: AnimalEntry[],
    parks: ParkRecord[]
): SpeciesMastery {
    const unlockedEntries = entries.filter((e) => !e.isLocked);
    const months = new Set<number>();
    const seasons = new Set<string>();
    const places = new Set<string>();

    for (const entry of unlockedEntries) {
        const dt = new Date(entry.timestamp);
        if (!Number.isNaN(dt.getTime())) {
            const m = dt.getMonth();
            months.add(m);
            seasons.add(getMeteorologicalSeason(m));
        }

        if (typeof entry.lat === 'number' && typeof entry.lng === 'number') {
            const matchedPark =
                parks.length > 0
                    ? findNearestPark(entry.lat, entry.lng, parks, 45)
                    : null;
            if (matchedPark) {
                places.add(`park-${matchedPark.park.id}`);
            } else {
                const latBucket = (Math.round(entry.lat * 4) / 4).toFixed(2);
                const lngBucket = (Math.round(entry.lng * 4) / 4).toFixed(2);
                places.add(`cell-${latBucket},${lngBucket}`);
            }
        }
    }

    const unlocked = unlockedEntries.length >= 1;
    const distinctMonths = months.size;
    const distinctSeasons = seasons.size;
    const distinctPlaces = places.size;

    const stamps: MasteryStamp[] = [
        {
            id: 'first_ink',
            label: 'First Ink',
            progressText: unlocked ? '1/1' : '0/1',
            earned: unlocked,
        },
        {
            id: 'multi_season',
            label: 'Multi-Season',
            progressText: `${Math.min(2, distinctSeasons)}/2 Seasons`,
            earned: distinctSeasons >= 2,
        },
        {
            id: 'three_months',
            label: '3 Months',
            progressText: `${Math.min(3, distinctMonths)}/3 Mo`,
            earned: distinctMonths >= 3,
        },
        {
            id: 'three_places',
            label: '3 Places',
            progressText: `${Math.min(3, distinctPlaces)}/3 Places`,
            earned: distinctPlaces >= 3,
        },
    ];

    const earnedCount = stamps.filter((s) => s.earned).length;
    return {
        unlocked,
        distinctMonths,
        distinctSeasons,
        distinctPlaces,
        stamps,
        earnedCount,
        isMastered: earnedCount === 4,
    };
}
