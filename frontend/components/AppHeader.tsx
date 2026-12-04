'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Compass, Camera, BookOpen, Map, User } from 'lucide-react';
import UserHeader from './UserHeader';
import { useApp } from '@/lib/AppContext';

interface AppHeaderProps {
    observedCount?: number;
    totalCount?: number;
    filter?: string;
}

export default function AppHeader({ observedCount, totalCount, filter }: AppHeaderProps) {
    const pathname = usePathname();
    const { allSpecies, isUnlocked } = useApp();

    const isTrailhead = pathname === '/';
    const isSpot = pathname?.startsWith('/spot');
    const isAnidex = pathname?.startsWith('/anidex');
    const isMap = pathname === '/map';
    const isYou = pathname?.startsWith('/you');

    const unlockedTotal = observedCount ?? allSpecies.filter((s) => isUnlocked(s.name)).length;
    const speciesTotal = totalCount ?? (allSpecies.length || 100);

    return (
        <header className="bg-[#F7F3E8] text-[#162A20] px-4 sm:px-8 lg:px-10 py-3 sticky top-0 z-50 border-b-2 border-[#162A20]">
            <div className="flex justify-between md:grid md:grid-cols-[1fr_auto_1fr] items-center w-full gap-4">
                {/* Brand Mark — Left Column */}
                <Link href="/" className="flex items-center gap-2.5 group md:justify-self-start">
                    <div className="w-[50px] h-[50px] -my-1 flex items-center justify-center shrink-0 group-hover:scale-105 transition-transform">
                        <img
                            src="/mascot/pika-hero.png"
                            alt="rustle.life Pika Mascot"
                            className="w-full h-full object-contain drop-shadow-[0_2px_2px_rgba(22,42,32,0.14)]"
                        />
                    </div>
                    <div className="flex flex-col leading-none">
                        <div className="flex items-baseline gap-1">
                            <span className="font-brand text-[28px] sm:text-[31px] font-black tracking-[-0.02em] text-[#162A20] leading-none">
                                rustle
                            </span>
                            <span className="font-mono-tech text-xs sm:text-[13px] font-extrabold tracking-wide text-[#C84B31]">
                                .life
                            </span>
                        </div>
                        <p className="text-[9.5px] 2xl:text-[10px] text-[#5A655E] font-mono-tech font-bold tracking-[0.02em] 2xl:tracking-wider whitespace-nowrap mt-0.5 hidden xl:block">
                            SPOT • STAMP • COLLECT NORTH AMERICAN WILDLIFE
                        </p>
                    </div>
                </Link>

                {/* Desktop Tactile 5-Tab Pill Navigation — True Dead-Center */}
                <nav className="hidden md:flex items-center gap-2 md:justify-self-center">
                    <Link
                        href="/"
                        className={`tactile-btn px-3.5 py-2 rounded-full text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 ${
                            isTrailhead
                                ? 'bg-[#162A20] text-[#F4DE9B]'
                                : 'bg-[#FBF8F1] text-[#162A20] hover:bg-[#F4DE9B]'
                        }`}
                    >
                        <Compass size={14} />
                        <span>Trailhead</span>
                    </Link>
                    <Link
                        href="/anidex"
                        className={`tactile-btn px-3.5 py-2 rounded-full text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 ${
                            isAnidex
                                ? 'bg-[#162A20] text-[#F4DE9B]'
                                : 'bg-[#FBF8F1] text-[#162A20] hover:bg-[#F4DE9B]'
                        }`}
                    >
                        <BookOpen size={14} />
                        <span>AniDex</span>
                        <span
                            className={`px-1.5 py-0.5 rounded-full text-[10px] font-mono-tech ${
                                isAnidex
                                    ? 'bg-[#C84B31] text-[#FBF8F1]'
                                    : 'bg-[#EAE3D2] text-[#162A20]'
                            }`}
                        >
                            {unlockedTotal}/{speciesTotal}
                        </span>
                    </Link>
                    <Link
                        href="/spot"
                        className={`tactile-btn px-4 py-2 rounded-full text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 ${
                            isSpot
                                ? 'bg-[#C84B31] text-[#FBF8F1] ring-2 ring-[#F4DE9B]'
                                : 'bg-[#C84B31] text-[#FBF8F1] hover:bg-[#b23f27]'
                        }`}
                    >
                        <Camera size={14} />
                        <span>Spot</span>
                    </Link>
                    <Link
                        href="/map"
                        className={`tactile-btn px-3.5 py-2 rounded-full text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 ${
                            isMap
                                ? 'bg-[#E8B84B] text-[#162A20]'
                                : 'bg-[#FBF8F1] text-[#162A20] hover:bg-[#F4DE9B]'
                        }`}
                    >
                        <Map size={14} />
                        <span>Atlas</span>
                    </Link>
                    <Link
                        href="/you"
                        className={`tactile-btn px-3.5 py-2 rounded-full text-xs font-extrabold uppercase tracking-wider flex items-center gap-1.5 ${
                            isYou
                                ? 'bg-[#234733] text-[#F4DE9B]'
                                : 'bg-[#FBF8F1] text-[#162A20] hover:bg-[#F4DE9B]'
                        }`}
                    >
                        <User size={14} />
                        <span>You</span>
                    </Link>
                </nav>

                {/* Right Column: Collection Counter (Mobile) + Auth */}
                <div className="flex items-center gap-2.5 md:justify-self-end">
                    {isAnidex && (
                        <div className="md:hidden text-[11px] bg-[#F4DE9B] border-2 border-[#162A20] tactile-shadow-sm px-2.5 py-1 rounded-full font-mono-tech font-bold text-[#162A20] flex items-center gap-1.5">
                            <span className="w-2 h-2 bg-[#C84B31] rounded-full"></span>
                            <span>{unlockedTotal}</span>
                            <span className="opacity-50">/</span>
                            <span>{speciesTotal}</span>
                            {filter && filter !== 'Total' && (
                                <span className="hidden xs:inline">({filter.toUpperCase()})</span>
                            )}
                        </div>
                    )}
                    <UserHeader />
                </div>
            </div>
        </header>
    );
}
