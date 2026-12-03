'use client';

import { useParams, useRouter, useSearchParams } from 'next/navigation';
import { Suspense } from 'react';
import Link from 'next/link';
import { ArrowLeft } from 'lucide-react';
import { useApp } from '@/lib/AppContext';
import AppHeader from '@/components/AppHeader';
import SpeciesCollectorCard from '@/components/SpeciesCollectorCard';

function SpeciesDetailContent() {
    const params = useParams();
    const router = useRouter();
    const searchParams = useSearchParams();
    const { allSpecies, getStaticInfo } = useApp();

    const speciesName = decodeURIComponent(params.id as string);
    const speciesInfo = getStaticInfo(speciesName);

    const tabParam = searchParams.get('tab');
    const initialTab: 'map' | 'where' | 'taxonomy' =
        tabParam === 'where' || tabParam === 'taxonomy' ? tabParam : 'map';
    const initialFlipped = searchParams.get('side') === 'back';

    if (!speciesInfo) {
        return (
            <main className="min-h-screen bg-[#EAE3D2] flex flex-col">
                <AppHeader />
                <div className="flex-1 flex items-center justify-center p-6">
                    <div className="bg-[#FBF8F1] p-8 rounded-2xl border-2 border-[#162A20] tactile-shadow text-center">
                        <p className="font-editorial text-3xl text-[#162A20] mb-3">
                            Collector Plate Not Found
                        </p>
                        <Link
                            href="/anidex"
                            className="tactile-btn inline-block px-5 py-2.5 rounded-full bg-[#C84B31] text-[#FBF8F1] text-xs font-extrabold uppercase tracking-wider"
                        >
                            ← Back to AniDex Deck
                        </Link>
                    </div>
                </div>
            </main>
        );
    }

    const sortedAll = [...allSpecies].sort((a, b) => a.name.localeCompare(b.name));
    const plateNum = String(
        Math.max(1, sortedAll.findIndex((s) => s.name === speciesName) + 1)
    ).padStart(3, '0');

    return (
        <main className="min-h-screen bg-[#EAE3D2] text-[#162A20] pb-28">
            <AppHeader />
            <div className="max-w-5xl mx-auto px-4 pt-5">
                <div className="mb-3">
                    <button
                        onClick={() => router.push('/anidex')}
                        className="tactile-btn px-4 py-2 rounded-full bg-[#FBF8F1] hover:bg-[#F4DE9B] text-[#162A20] text-xs font-extrabold uppercase tracking-wider inline-flex items-center gap-2 cursor-pointer"
                    >
                        <ArrowLeft size={15} />
                        <span>Back to Deck</span>
                    </button>
                </div>

                <SpeciesCollectorCard
                    speciesInfo={speciesInfo}
                    plateNum={plateNum}
                    initialTab={initialTab}
                    initialFlipped={initialFlipped}
                    initialOpenDrawer={Boolean(tabParam)}
                />
            </div>
        </main>
    );
}

export default function SpeciesDetailPage() {
    return (
        <Suspense
            fallback={
                <div className="min-h-screen bg-[#EAE3D2] flex items-center justify-center font-mono-tech text-xs font-bold uppercase">
                    Opening Collector Plate...
                </div>
            }
        >
            <SpeciesDetailContent />
        </Suspense>
    );
}
