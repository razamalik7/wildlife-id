'use client';

import AppHeader from '@/components/AppHeader';
import FieldFooter from '@/components/FieldFooter';
import Link from 'next/link';

export default function PrivacyPage() {
    return (
        <main className="min-h-screen bg-[#EAE3D2] text-[#162A20] pb-24 md:pb-8 flex flex-col">
            <AppHeader />

            <div className="max-w-3xl mx-auto w-full px-4 sm:px-6 pt-8 pb-6 flex-1">
                <div className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow-lg p-6 sm:p-9 space-y-6">
                    <div className="flex items-center gap-3 pb-4 border-b-2 border-[#162A20]/15">
                        <img
                            src="/mascot/pika-face-friendly.png"
                            alt="Rustle Pika"
                            className="w-12 h-12 object-contain shrink-0"
                        />
                        <div>
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] block">
                                RUSTLE.LIFE · LEGAL FIELD NOTE
                            </span>
                            <h1 className="font-editorial text-3xl sm:text-4xl text-[#162A20] leading-none mt-0.5">
                                Privacy Policy
                            </h1>
                            <p className="font-mono-tech text-[11px] font-bold text-[#5A655E] mt-1">
                                Last updated: April 2026
                            </p>
                        </div>
                    </div>

                    <div className="space-y-5 text-sm leading-relaxed text-[#162A20]/90">
                        <section className="space-y-1.5">
                            <h2 className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20]">
                                1. What Rustle Collects
                            </h2>
                            <p>
                                When you create a Field Pass (via email or Google Sign-In powered by Supabase Auth),
                                we receive your email address and basic account identifier so your AniDex deck,
                                Polaroids, and park stamps sync across devices.
                            </p>
                        </section>

                        <section className="space-y-1.5">
                            <h2 className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20]">
                                2. Wildlife Photos &amp; OOGWAY Analysis
                            </h2>
                            <p>
                                Photos you upload are processed by our OOGWAY wildlife vision pipeline (YOLOv8 +
                                species classifier) to identify North American animals. Signed-in sightings and their
                                Polaroid thumbnails are stored in your Supabase account; guest uploads stay temporary
                                in your browser unless you create an account.
                            </p>
                        </section>

                        <section className="space-y-1.5">
                            <h2 className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20]">
                                3. Optional Location &amp; GPS Data
                            </h2>
                            <p>
                                Location pins and browser GPS are strictly optional and used only to verify local
                                range likelihood, check seasonal presence in nearby parks, and stamp your personal
                                Field Atlas and Polaroids. We never sell or broker location data to advertisers.
                            </p>
                        </section>

                        <section className="space-y-1.5">
                            <h2 className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20]">
                                4. Local Browser Storage
                            </h2>
                            <p>
                                Rustle uses browser <code className="font-mono-tech bg-[#F7F3E8] px-1.5 py-0.5 rounded border border-[#162A20]/20">localStorage</code>{' '}
                                to preserve session state, offline Polaroid field notes, and onboarding preferences.
                            </p>
                        </section>

                        <section className="space-y-1.5">
                            <h2 className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20]">
                                5. Your Controls &amp; Deletion
                            </h2>
                            <p>
                                You can sign out anytime from your Ranger Pass or{' '}
                                <Link href="/you" className="text-[#C84B31] font-extrabold underline">
                                    You
                                </Link>{' '}
                                page. To request full deletion of your account and stored observations, contact{' '}
                                <a
                                    href="mailto:support@rustle.life"
                                    className="text-[#C84B31] font-extrabold underline"
                                >
                                    support@rustle.life
                                </a>
                                .
                            </p>
                        </section>
                    </div>
                </div>
            </div>

            <FieldFooter />
        </main>
    );
}
