'use client';

import AppHeader from '@/components/AppHeader';
import FieldFooter from '@/components/FieldFooter';
import Link from 'next/link';

export default function TermsPage() {
    return (
        <main className="min-h-screen bg-[#EAE3D2] text-[#162A20] pb-24 md:pb-8 flex flex-col">
            <AppHeader />

            <div className="max-w-3xl mx-auto w-full px-4 sm:px-6 pt-8 pb-6 flex-1">
                <div className="bg-[#FBF8F1] rounded-3xl border-2 border-[#162A20] tactile-shadow-lg p-6 sm:p-9 space-y-6">
                    <div className="flex items-center gap-3 pb-4 border-b-2 border-[#162A20]/15">
                        <img
                            src="/mascot/pika-face-curious.png"
                            alt="Rustle Pika"
                            className="w-12 h-12 object-contain shrink-0"
                        />
                        <div>
                            <span className="font-mono-tech text-[10px] font-extrabold uppercase tracking-widest text-[#C84B31] block">
                                RUSTLE.LIFE · LEGAL FIELD NOTE
                            </span>
                            <h1 className="font-editorial text-3xl sm:text-4xl text-[#162A20] leading-none mt-0.5">
                                Terms of Service
                            </h1>
                            <p className="font-mono-tech text-[11px] font-bold text-[#5A655E] mt-1">
                                Last updated: April 2026
                            </p>
                        </div>
                    </div>

                    <div className="space-y-5 text-sm leading-relaxed text-[#162A20]/90">
                        <section className="space-y-1.5">
                            <h2 className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20]">
                                1. Using Rustle
                            </h2>
                            <p>
                                Rustle (rustle.life) is an educational wildlife field guide, identification tool
                                powered by OOGWAY, and personal sighting log for North American fauna. By accessing
                                the site, you agree to use it respectfully and lawfully.
                            </p>
                        </section>

                        <section className="space-y-1.5">
                            <h2 className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20]">
                                2. Wildlife Safety &amp; AI Predictions
                            </h2>
                            <p>
                                AI species identifications, range maps, and local sighting statistics are informational
                                only and may occasionally misclassify animals—especially venomous snakes, bears, or
                                distant subjects. Always keep a safe distance, respect park regulations, and never
                                rely solely on automated output for safety decisions.
                            </p>
                        </section>

                        <section className="space-y-1.5">
                            <h2 className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20]">
                                3. Your Content
                            </h2>
                            <p>
                                You retain ownership of every wildlife photograph and personal field note you upload.
                                You grant Rustle permission to process and store your images solely to deliver
                                identification, Polaroids, and Field Atlas features to your account.
                            </p>
                        </section>

                        <section className="space-y-1.5">
                            <h2 className="font-mono-tech text-xs font-extrabold uppercase tracking-wider text-[#162A20]">
                                4. Availability &amp; Contact
                            </h2>
                            <p>
                                Rustle is provided &ldquo;as is&rdquo; without warranty of uninterrupted uptime. See our{' '}
                                <Link href="/privacy" className="text-[#C84B31] font-extrabold underline">
                                    Privacy Policy
                                </Link>{' '}
                                or email{' '}
                                <a
                                    href="mailto:support@rustle.life"
                                    className="text-[#C84B31] font-extrabold underline"
                                >
                                    support@rustle.life
                                </a>{' '}
                                with questions.
                            </p>
                        </section>
                    </div>
                </div>
            </div>

            <FieldFooter />
        </main>
    );
}
