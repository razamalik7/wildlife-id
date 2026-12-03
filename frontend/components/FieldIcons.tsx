'use client';

import { EcosystemId, EcosystemMeta } from '@/lib/ecosystems';

interface BiomeIconProps {
    id: EcosystemId | 'all';
    size?: number;
    className?: string;
}

/**
 * Custom Field Press vector icons for all 9 North American biomes (+ All Biomes globe).
 * Uses `currentColor` so badges, buttons, and dark/light chips tint cleanly.
 */
export function BiomeIcon({ id, size = 15, className = '' }: BiomeIconProps) {
    const common = {
        width: size,
        height: size,
        viewBox: '0 0 24 24',
        fill: 'none',
        stroke: 'currentColor',
        strokeWidth: 2,
        strokeLinecap: 'round' as const,
        strokeLinejoin: 'round' as const,
        className: `shrink-0 ${className}`.trim(),
        'aria-hidden': true as const,
    };

    switch (id) {
        case 'all':
            return (
                <svg {...common}>
                    <circle cx="12" cy="12" r="9" />
                    <ellipse cx="12" cy="12" rx="4" ry="9" />
                    <line x1="3.5" y1="9" x2="20.5" y2="9" />
                    <line x1="3.5" y1="15" x2="20.5" y2="15" />
                </svg>
            );

        case 'forest':
            // Broadleaf deciduous woodland tree
            return (
                <svg {...common}>
                    <path d="M12 3.5a5 5 0 0 0-4.7 3.3A4 4 0 0 0 6.5 14.5h11a4 4 0 0 0-.8-7.7A5 5 0 0 0 12 3.5Z" />
                    <line x1="12" y1="12.5" x2="12" y2="21" />
                    <line x1="9" y1="10.5" x2="12" y2="13.5" />
                    <line x1="15" y1="10.5" x2="12" y2="13.5" />
                </svg>
            );

        case 'taiga':
            // 3-tiered boreal spruce conifer pine
            return (
                <svg {...common}>
                    <polygon points="12,3 7.5,9.5 16.5,9.5" />
                    <polygon points="12,7.5 6,14 18,14" />
                    <polygon points="12,12 4.5,18.5 19.5,18.5" />
                    <line x1="12" y1="18.5" x2="12" y2="21.5" />
                </svg>
            );

        case 'tundra':
            // 6-ray arctic crystal
            return (
                <svg {...common}>
                    <line x1="12" y1="2.5" x2="12" y2="21.5" />
                    <line x1="3.8" y1="7.25" x2="20.2" y2="16.75" />
                    <line x1="20.2" y1="7.25" x2="3.8" y2="16.75" />
                    <polyline points="9.5,4.8 12,7.2 14.5,4.8" />
                    <polyline points="9.5,19.2 12,16.8 14.5,19.2" />
                    <polyline points="5.2,9.8 7.5,9.4 6.6,7.1" />
                    <polyline points="18.8,14.2 16.5,14.6 17.4,16.9" />
                </svg>
            );

        case 'alpine':
            // Twin high mountain crags with snowcap ridge
            return (
                <svg {...common}>
                    <polygon points="2.5,19.5 9.5,5.5 16.5,19.5" />
                    <polyline points="13.5,13.5 16.5,9 21.5,19.5 16.5,19.5" />
                    <polyline points="6.8,11 9.5,12.5 12.2,11" />
                </svg>
            );

        case 'wetland':
            // Cattails & marsh ripples
            return (
                <svg {...common}>
                    <line x1="8" y1="17" x2="8" y2="4" />
                    <rect x="6.5" y="6" width="3" height="6" rx="1.5" fill="currentColor" stroke="none" />
                    <line x1="16" y1="17" x2="16" y2="6.5" />
                    <rect x="14.5" y="8" width="3" height="5" rx="1.5" fill="currentColor" stroke="none" />
                    <path d="M3 19.5q2.5-1.5 5 0t5 0t5 0t3 0" />
                    <path d="M5 17q2-1 4 0t4 0t6 0" />
                </svg>
            );

        case 'coastal':
            // Curling ocean wave with sea crest
            return (
                <svg {...common}>
                    <path d="M3 14.5c2.2-4.8 6.8-7 10.5-5.5c2.8 1.1 3.6 3.8 1.5 5.2c-1.8 1.2-4.2-.2-3.5-2.1" />
                    <path d="M3 17.5c3 1.6 6 1.6 9 0c3-1.6 6-1.6 9 0" />
                    <path d="M3 20.5c3 1.2 6 1.2 9 0c3-1.2 6-1.2 9 0" />
                </svg>
            );

        case 'meadow':
            // Fanning prairie grass & seed stalks
            return (
                <svg {...common}>
                    <path d="M12 20V5" />
                    <path d="M12 20c0-6-3-10.5-6.5-12.5" />
                    <path d="M12 20c0-6 3-10.5 6.5-12.5" />
                    <path d="M9.5 7.5l2.5-2.5l2.5 2.5" />
                    <line x1="4" y1="20" x2="20" y2="20" />
                </svg>
            );

        case 'arid':
            // Saguaro cactus with twin arms
            return (
                <svg {...common}>
                    <path d="M12 21V5a2 2 0 0 0-2 2v14" fill="none" />
                    <line x1="12" y1="4.5" x2="12" y2="21" strokeWidth="2.6" />
                    <path d="M12 13.5H8a2 2 0 0 1-2-2V8.5" />
                    <path d="M12 11.5h4a2 2 0 0 0 2-2V7" />
                    <line x1="5" y1="21" x2="19" y2="21" />
                </svg>
            );

        case 'rainforest':
            // Tropical palm / split monstera botanical frond
            return (
                <svg {...common}>
                    <path d="M12 21c0-6.5 2-12 6.5-16.5" />
                    <path d="M18.5 4.5C12 4 6.5 8 6.5 14c0 2.8 1.7 4.5 4.5 4.5c5.5 0 8.5-5.5 7.5-14Z" />
                    <line x1="9" y1="11" x2="13.5" y2="11" />
                    <line x1="10.5" y1="15" x2="15" y2="14.5" />
                </svg>
            );
    }
}

interface ClassIconProps {
    taxonClass: string;
    size?: number;
    className?: string;
}

/**
 * Custom Field Press vector icons for Linnaean taxonomic classes (+ All Classes).
 */
export function ClassIcon({ taxonClass, size = 14, className = '' }: ClassIconProps) {
    const common = {
        width: size,
        height: size,
        viewBox: '0 0 24 24',
        fill: 'none',
        stroke: 'currentColor',
        strokeWidth: 2,
        strokeLinecap: 'round' as const,
        strokeLinejoin: 'round' as const,
        className: `shrink-0 ${className}`.trim(),
        'aria-hidden': true as const,
    };

    switch (taxonClass) {
        case 'Mammalia':
            // Crisp mammal paw print
            return (
                <svg {...common}>
                    <ellipse cx="6.2" cy="9.2" rx="1.6" ry="2.2" fill="currentColor" stroke="none" />
                    <ellipse cx="9.9" cy="6.2" rx="1.6" ry="2.3" fill="currentColor" stroke="none" />
                    <ellipse cx="14.1" cy="6.2" rx="1.6" ry="2.3" fill="currentColor" stroke="none" />
                    <ellipse cx="17.8" cy="9.2" rx="1.6" ry="2.2" fill="currentColor" stroke="none" />
                    <path
                        d="M12 11.2c-2.6 0-4.8 2.2-4.8 4.4c0 1.6 1.2 2.9 2.7 2.9c1 0 1.4-.5 2.1-.5s1.1.5 2.1.5c1.5 0 2.7-1.3 2.7-2.9c0-2.2-2.2-4.4-4.8-4.4Z"
                        fill="currentColor"
                        stroke="none"
                    />
                </svg>
            );

        case 'Aves':
            // Soaring bird silhouette / swept wings
            return (
                <svg {...common}>
                    <path d="M3 10.5c3.5-3.2 7.2-1.8 9 1.5c1.8-3.3 5.5-4.7 9-1.5c-3.5 1.2-6 3.5-7.5 6.5c-.8 1.5-2.2 1.5-3 0c-1.5-3-4-5.3-7.5-6.5Z" />
                    <circle cx="12" cy="7.2" r="1.4" fill="currentColor" stroke="none" />
                </svg>
            );

        case 'Reptilia':
            // Reptile / gecko dorsal silhouette
            return (
                <svg {...common}>
                    <ellipse cx="12" cy="11" rx="2.6" ry="5.5" />
                    <circle cx="12" cy="4.2" r="1.6" fill="currentColor" stroke="none" />
                    <path d="M12 16.5c0 2.5 2.2 3.8 4.5 3.8" />
                    <polyline points="9.5,8.2 6.5,6.5 5.5,8" />
                    <polyline points="14.5,8.2 17.5,6.5 18.5,8" />
                    <polyline points="9.6,13.5 6.5,15 5.5,13.5" />
                    <polyline points="14.4,13.5 17.5,15 18.5,13.5" />
                </svg>
            );

        case 'Amphibia':
            // Stylized frog head & posture
            return (
                <svg {...common}>
                    <ellipse cx="12" cy="14" rx="6" ry="4.5" />
                    <circle cx="8.2" cy="8.5" r="2" />
                    <circle cx="15.8" cy="8.5" r="2" />
                    <path d="M9.5 15.2q2.5 1.4 5 0" />
                    <path d="M6.5 16.5L4 19.5h3" />
                    <path d="M17.5 16.5L20 19.5h-3" />
                </svg>
            );

        case 'Insecta':
            // Symmetric butterfly wings
            return (
                <svg {...common}>
                    <line x1="12" y1="6.5" x2="12" y2="18.5" />
                    <polyline points="10.2,4.5 12,6.8 13.8,4.5" />
                    <path d="M12 10.5C9.5 6 4 6.5 4.2 10.5c.2 3 3.8 4 7.8 2.5" />
                    <path d="M12 10.5c2.5-4.5 8-4 7.8 0c-.2 3-3.8 4-7.8 2.5" />
                    <path d="M12 13c-3 .5-6 2.5-5 5c1 2.2 3.8 1 5-1" />
                    <path d="M12 13c3 .5 6 2.5 5 5c-1 2.2-3.8 1-5-1" />
                </svg>
            );

        case 'Arachnida':
            // Spider body & 8 jointed legs
            return (
                <svg {...common}>
                    <circle cx="12" cy="8.5" r="2.2" fill="currentColor" stroke="none" />
                    <ellipse cx="12" cy="14" rx="3" ry="3.6" fill="currentColor" stroke="none" />
                    <polyline points="9.8,8.5 6.5,5.5 4.5,7" />
                    <polyline points="14.2,8.5 17.5,5.5 19.5,7" />
                    <polyline points="9.5,11 5.5,10 3.8,12" />
                    <polyline points="14.5,11 18.5,10 20.2,12" />
                    <polyline points="9.2,13.5 5.2,14.5 4.2,17.2" />
                    <polyline points="14.8,13.5 18.8,14.5 19.8,17.2" />
                    <polyline points="10,16 7,19.5" />
                    <polyline points="14,16 17,19.5" />
                </svg>
            );

        default:
            // 'All' four-card grid
            return (
                <svg {...common}>
                    <rect x="4" y="4" width="6.5" height="6.5" rx="1.2" />
                    <rect x="13.5" y="4" width="6.5" height="6.5" rx="1.2" />
                    <rect x="4" y="13.5" width="6.5" height="6.5" rx="1.2" />
                    <rect x="13.5" y="13.5" width="6.5" height="6.5" rx="1.2" />
                </svg>
            );
    }
}

interface BiomeIconBadgeProps {
    ecosystem: EcosystemMeta;
    size?: 'xs' | 'sm';
}

/**
 * Compact icon-only biome stamp for deck tiles (no text label; hover title shows biome name).
 */
export function BiomeIconBadge({ ecosystem, size = 'sm' }: BiomeIconBadgeProps) {
    const dim = size === 'xs' ? 'w-5 h-5' : 'w-6 h-6';
    const iconPx = size === 'xs' ? 12 : 14;
    return (
        <span
            title={ecosystem.name}
            aria-label={ecosystem.name}
            style={{
                backgroundColor: ecosystem.bgTint,
                color: ecosystem.color,
                borderColor: '#162A20',
            }}
            className={`${dim} rounded-full border inline-flex items-center justify-center shrink-0`}
        >
            <BiomeIcon id={ecosystem.id} size={iconPx} />
        </span>
    );
}
