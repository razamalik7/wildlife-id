'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { Compass, Camera, BookOpen, Map, User } from 'lucide-react';

export default function BottomNav() {
    const pathname = usePathname();
    const isTrailhead = pathname === '/';
    const isSpot = pathname?.startsWith('/spot');
    const isAnidex = pathname?.startsWith('/anidex');
    const isMap = pathname === '/map';
    const isYou = pathname?.startsWith('/you');

    return (
        <nav className="md:hidden fixed bottom-0 left-0 right-0 bg-[#F7F3E8]/95 backdrop-blur-xs border-t-2 border-[#162A20] z-[1200] px-2 pt-1.5 pb-[max(0.5rem,env(safe-area-inset-bottom))] shadow-[0_-4px_16px_rgba(22,42,32,0.12)]">
            <div className="grid grid-cols-5 items-center gap-1.5 max-w-lg mx-auto">
                <Link
                    href="/"
                    className={`tactile-btn min-h-[48px] py-1.5 px-1 rounded-2xl flex flex-col items-center justify-center gap-0.5 text-[9px] font-extrabold uppercase tracking-wider leading-none ${
                        isTrailhead
                            ? 'bg-[#162A20] text-[#F4DE9B]'
                            : 'bg-[#FBF8F1] text-[#162A20]'
                    }`}
                >
                    <Compass size={16} />
                    <span>Home</span>
                </Link>
                <Link
                    href="/anidex"
                    className={`tactile-btn min-h-[48px] py-1.5 px-1 rounded-2xl flex flex-col items-center justify-center gap-0.5 text-[9px] font-extrabold uppercase tracking-wider leading-none ${
                        isAnidex
                            ? 'bg-[#162A20] text-[#F4DE9B]'
                            : 'bg-[#FBF8F1] text-[#162A20]'
                    }`}
                >
                    <BookOpen size={16} />
                    <span>AniDex</span>
                </Link>
                <Link
                    href="/spot"
                    className={`tactile-btn min-h-[50px] py-1.5 px-1 rounded-2xl flex flex-col items-center justify-center gap-0.5 text-[9px] font-extrabold uppercase tracking-wider leading-none ${
                        isSpot
                            ? 'bg-[#C84B31] text-[#FBF8F1] ring-2 ring-[#F4DE9B]'
                            : 'bg-[#C84B31] text-[#FBF8F1]'
                    }`}
                >
                    <Camera size={17} />
                    <span>Spot</span>
                </Link>
                <Link
                    href="/map"
                    className={`tactile-btn min-h-[48px] py-1.5 px-1 rounded-2xl flex flex-col items-center justify-center gap-0.5 text-[9px] font-extrabold uppercase tracking-wider leading-none ${
                        isMap
                            ? 'bg-[#E8B84B] text-[#162A20]'
                            : 'bg-[#FBF8F1] text-[#162A20]'
                    }`}
                >
                    <Map size={16} />
                    <span>Atlas</span>
                </Link>
                <Link
                    href="/you"
                    className={`tactile-btn min-h-[48px] py-1.5 px-1 rounded-2xl flex flex-col items-center justify-center gap-0.5 text-[9px] font-extrabold uppercase tracking-wider leading-none ${
                        isYou
                            ? 'bg-[#234733] text-[#F4DE9B]'
                            : 'bg-[#FBF8F1] text-[#162A20]'
                    }`}
                >
                    <User size={16} />
                    <span>You</span>
                </Link>
            </div>
        </nav>
    );
}
