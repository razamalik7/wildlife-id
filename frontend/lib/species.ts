// Single source of truth for species icon slugs and URLs.

export function speciesSlug(name: string): string {
    return name.toLowerCase().replace(/ /g, '_');
}

// 1024px WebP derivatives for Stage 2 expanded cards & E2 magazine covers
export function speciesIconUrl(name: string): string {
    return `/icons/web/${speciesSlug(name)}.webp`;
}

// 256px WebP thumbnails (~7-12 KB) for instant AniDex grid & map pin loading
export function speciesThumbUrl(name: string): string {
    return `/icons/thumb/${speciesSlug(name)}.webp`;
}

// 256px pre-baked 2-tone Spruce + Gold woodcut silhouettes (zero runtime CSS filter lag)
export function speciesSilhouetteUrl(name: string): string {
    return `/icons/sil/${speciesSlug(name)}.webp`;
}
