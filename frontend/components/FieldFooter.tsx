'use client';

import Link from 'next/link';

export default function FieldFooter() {
    return (
        <footer className="max-w-7xl mx-auto w-full px-4 sm:px-8 pt-4 pb-8 mt-6 border-t-2 border-[#162A20]/15">
            <div className="flex flex-col sm:flex-row items-center justify-between gap-3 text-xs font-mono-tech text-[#5A655E]">
                <div className="flex items-center gap-2.5">
                    <img
                        src="/mascot/pika-face-friendly.png"
                        alt="Rustle Pika"
                        className="w-6 h-6 object-contain"
                    />
                    <span className="font-extrabold text-[#162A20] tracking-tight">
                        rustle.life
                    </span>
                    <span className="opacity-45">·</span>
                    <span className="font-bold uppercase tracking-wider text-[10px]">
                        Powered by OOGWAY
                    </span>
                </div>

                <div className="flex items-center gap-4 text-[11px] font-bold uppercase tracking-wider">
                    <Link
                        href="/anidex"
                        className="hover:text-[#162A20] transition-colors"
                    >
                        AniDex
                    </Link>
                    <Link
                        href="/you"
                        className="hover:text-[#162A20] transition-colors"
                    >
                        You
                    </Link>
                    <Link
                        href="/privacy"
                        className="hover:text-[#C84B31] underline decoration-[#162A20]/30 underline-offset-2 transition-colors"
                    >
                        Privacy Policy
                    </Link>
                    <Link
                        href="/terms"
                        className="hover:text-[#C84B31] underline decoration-[#162A20]/30 underline-offset-2 transition-colors"
                    >
                        Terms of Service
                    </Link>
                </div>
            </div>
        </footer>
    );
}
