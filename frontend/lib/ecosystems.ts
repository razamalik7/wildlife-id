import { SpeciesInfo } from './AppContext';

export type EcosystemId =
    | 'forest'
    | 'taiga'
    | 'tundra'
    | 'alpine'
    | 'wetland'
    | 'coastal'
    | 'meadow'
    | 'arid'
    | 'rainforest';

export interface EcosystemMeta {
    id: EcosystemId;
    name: string;
    shortName: string;
    icon: string;
    color: string;
    bgTint: string;
    borderColor: string;
    accentColor: string;
    description: string;
}

export const ECOSYSTEMS: Record<EcosystemId, EcosystemMeta> = {
    forest: {
        id: 'forest',
        name: 'Temperate Forest',
        shortName: 'Forest',
        icon: 'forest',
        color: '#1E4631',
        bgTint: '#E6EFEA',
        borderColor: '#2A5C43',
        accentColor: '#C84B31',
        description: 'Hardwood ridges, mixed conifer woods & woodland understory'
    },
    taiga: {
        id: 'taiga',
        name: 'Boreal & Taiga',
        shortName: 'Taiga',
        icon: 'taiga',
        color: '#184A3E',
        bgTint: '#DFECE8',
        borderColor: '#246252',
        accentColor: '#E8B84B',
        description: 'Northern spruce-fir boreal woods, muskeg & Pacific conifer forests'
    },
    tundra: {
        id: 'tundra',
        name: 'Arctic & Tundra',
        shortName: 'Tundra',
        icon: 'tundra',
        color: '#46687A',
        bgTint: '#E5EEF3',
        borderColor: '#557D91',
        accentColor: '#E8B84B',
        description: 'Arctic sea ice, windswept coastal tundra & northern barrens'
    },
    alpine: {
        id: 'alpine',
        name: 'Alpine & Mountain',
        shortName: 'Alpine',
        icon: 'alpine',
        color: '#523F2D',
        bgTint: '#EFE9E1',
        borderColor: '#6D543D',
        accentColor: '#C84B31',
        description: 'High rocky peaks, talus slopes, cliffs & subalpine ridges'
    },
    wetland: {
        id: 'wetland',
        name: 'Freshwater & Wetland',
        shortName: 'Wetland',
        icon: 'wetland',
        color: '#2D5A3C',
        bgTint: '#E4F0E8',
        borderColor: '#3B6E4C',
        accentColor: '#E8B84B',
        description: 'Rivers, marshes, vernal pools, swamps & riparian banks'
    },
    coastal: {
        id: 'coastal',
        name: 'Coastal & Marine',
        shortName: 'Coastal',
        icon: 'coastal',
        color: '#235365',
        bgTint: '#E3EEF2',
        borderColor: '#2B5B6C',
        accentColor: '#E8B84B',
        description: 'Rocky intertidal shores, estuaries, kelp beds & pelagic waters'
    },
    meadow: {
        id: 'meadow',
        name: 'Grassland & Prairie',
        shortName: 'Prairie',
        icon: 'meadow',
        color: '#8C6218',
        bgTint: '#F6EEDB',
        borderColor: '#B58326',
        accentColor: '#C84B31',
        description: 'Open prairies, upland meadows, savannas & agricultural edges'
    },
    arid: {
        id: 'arid',
        name: 'Desert & Canyon',
        shortName: 'Desert',
        icon: 'arid',
        color: '#9E3822',
        bgTint: '#F6E5E0',
        borderColor: '#C84B31',
        accentColor: '#E8B84B',
        description: 'Desert basins, red-rock canyons, scrubland & dry mesas'
    },
    rainforest: {
        id: 'rainforest',
        name: 'Tropical & Subtropical',
        shortName: 'Rainforest',
        icon: 'rainforest',
        color: '#135E3D',
        bgTint: '#DCF0E5',
        borderColor: '#1E7A50',
        accentColor: '#C84B31',
        description: 'Subtropical hammocks, neotropical jungles & humid broadleaf canopies'
    }
};

export const ECOSYSTEM_LIST: EcosystemMeta[] = Object.values(ECOSYSTEMS);

/**
 * Returns the primary ecosystem for a species, preferring the authoritative `ecosystem`
 * field from species_config.json and falling back to safe keyword classification.
 */
export function getSpeciesEcosystem(
    species?:
        | SpeciesInfo
        | {
              name: string;
              ecosystem?: string;
              ecosystems?: string[];
              description?: string;
              hotspots?: string[];
              taxonomy?: any;
          }
): EcosystemMeta {
    if (!species) return ECOSYSTEMS.forest;

    if (species.ecosystem && species.ecosystem in ECOSYSTEMS) {
        return ECOSYSTEMS[species.ecosystem as EcosystemId];
    }

    const sanitizedDesc = (species.description || '').replace(/\beast coast\b/gi, '');
    const text = `${species.name} ${sanitizedDesc} ${(species.hotspots || []).join(' ')} ${species.taxonomy?.class || ''} ${species.taxonomy?.family || ''}`.toLowerCase();

    // 1. Coastal & Marine keywords
    if (
        /\b(seal|sea lion|whale|dolphin|orca|walrus|puffin|pelican|gull|tern|albatross|cormorant|sea otter|sea turtle|manatee|shark|ocean|coastal|marine|channel islands|biscayne|kenai fjords)\b/.test(
            text
        )
    ) {
        return ECOSYSTEMS.coastal;
    }

    // 2. Arid & Canyon keywords
    if (
        text.includes('desert') ||
        text.includes('gila') ||
        text.includes('roadrunner') ||
        text.includes('rattlesnake') ||
        text.includes('sidewinder') ||
        text.includes('scorpion') ||
        text.includes('tarantula') ||
        text.includes('chuckwalla') ||
        text.includes('horned lizard') ||
        text.includes('collared lizard') ||
        text.includes('tortoise') ||
        text.includes('javelina') ||
        text.includes('peccary') ||
        text.includes('ringtail') ||
        text.includes('kit fox') ||
        text.includes('pronghorn') ||
        text.includes('kangaroo rat') ||
        text.includes('cactus') ||
        text.includes('joshua tree') ||
        text.includes('saguaro') ||
        text.includes('death valley') ||
        text.includes('big bend') ||
        text.includes('zion') ||
        text.includes('grand canyon') ||
        text.includes('arches')
    ) {
        return ECOSYSTEMS.arid;
    }

    // 3. Freshwater & Wetland keywords
    if (
        text.includes('frog') ||
        text.includes('toad') ||
        text.includes('salamander') ||
        text.includes('newt') ||
        text.includes('alligator') ||
        text.includes('crocodile') ||
        text.includes('turtle') ||
        text.includes('slider') ||
        text.includes('cooter') ||
        text.includes('terrapin') ||
        text.includes('watersnake') ||
        text.includes('cottonmouth') ||
        text.includes('beaver') ||
        text.includes('muskrat') ||
        text.includes('nutria') ||
        text.includes('river otter') ||
        text.includes('mink') ||
        text.includes('heron') ||
        text.includes('egret') ||
        text.includes('ibis') ||
        text.includes('spoonbill') ||
        text.includes('stork') ||
        text.includes('crane') ||
        text.includes('duck') ||
        text.includes('mallard') ||
        text.includes('goose') ||
        text.includes('swan') ||
        text.includes('loon') ||
        text.includes('grebe') ||
        text.includes('kingfisher') ||
        text.includes('osprey') ||
        text.includes('everglades') ||
        text.includes('congaree') ||
        text.includes('marsh') ||
        text.includes('swamp') ||
        text.includes('wetland') ||
        text.includes('pond') ||
        species.taxonomy?.class === 'Amphibia'
    ) {
        return ECOSYSTEMS.wetland;
    }

    // 4. Boreal & Alpine keywords
    if (
        text.includes('mountain goat') ||
        text.includes('bighorn') ||
        text.includes('dall sheep') ||
        text.includes('pika') ||
        text.includes('marmot') ||
        text.includes('wolverine') ||
        text.includes('lynx') ||
        text.includes('caribou') ||
        text.includes('moose') ||
        text.includes('polar bear') ||
        text.includes('grizzly') ||
        text.includes('snowy owl') ||
        text.includes('ptarmigan') ||
        text.includes('marten') ||
        text.includes('fisher') ||
        text.includes('ermine') ||
        text.includes('snowshoe hare') ||
        text.includes('arctic') ||
        text.includes('tundra') ||
        text.includes('alpine') ||
        text.includes('denali') ||
        text.includes('glacier national') ||
        text.includes('rocky mountain')
    ) {
        return ECOSYSTEMS.alpine;
    }

    // 5. Grassland & Meadow keywords
    if (
        text.includes('bison') ||
        text.includes('prairie') ||
        text.includes('badger') ||
        text.includes('ferret') ||
        text.includes('coyote') ||
        text.includes('jackrabbit') ||
        text.includes('cottontail') ||
        text.includes('ground squirrel') ||
        text.includes('meadowlark') ||
        text.includes('kestrel') ||
        text.includes('burrowing owl') ||
        text.includes('barn owl') ||
        text.includes('red-tailed hawk') ||
        text.includes('pheasant') ||
        text.includes('quail') ||
        text.includes('grouse') ||
        text.includes('monarch') ||
        text.includes('bumblebee') ||
        text.includes('grassland') ||
        text.includes('badlands') ||
        text.includes('wind cave') ||
        text.includes('theodore roosevelt')
    ) {
        return ECOSYSTEMS.meadow;
    }

    // Default: Temperate Forest
    return ECOSYSTEMS.forest;
}

/**
 * Returns all ecosystems a species inhabits (1-3 habitats, primary first).
 */
export function getSpeciesEcosystems(
    species?:
        | SpeciesInfo
        | {
              name: string;
              ecosystem?: string;
              ecosystems?: string[];
              description?: string;
              hotspots?: string[];
              taxonomy?: any;
          }
): EcosystemMeta[] {
    if (!species) return [ECOSYSTEMS.forest];
    const primary = getSpeciesEcosystem(species);
    const out: EcosystemMeta[] = [primary];
    const seen = new Set<EcosystemId>([primary.id]);

    for (const rawId of species.ecosystems || []) {
        if (rawId in ECOSYSTEMS) {
            const id = rawId as EcosystemId;
            if (!seen.has(id)) {
                seen.add(id);
                out.push(ECOSYSTEMS[id]);
            }
        }
    }
    return out;
}

export interface ParkRecord {
    id: number;
    name: string;
    state: string;
    country: string;
    type?: string;
    lat: number;
    lng: number;
}

export interface ParkCategoryMeta {
    type: string;
    label: string;
    emoji: string;
    color: string;
    defaultOn: boolean;
}

export const PARK_CATEGORIES: ParkCategoryMeta[] = [
    { type: 'National Park', label: 'US National Parks', emoji: '🏔️', color: '#E8B84B', defaultOn: true },
    { type: 'National Forest', label: 'US National Forests', emoji: '🌲', color: '#234733', defaultOn: false },
    { type: 'National Monument & Preserve', label: 'US Monuments & Preserves', emoji: '🏛️', color: '#8C6218', defaultOn: false },
    { type: 'Wildlife Refuge', label: 'US Wildlife Refuges', emoji: '🦆', color: '#2B5B6C', defaultOn: false },
    { type: 'State Park', label: 'US State Parks', emoji: '🏕️', color: '#C84B31', defaultOn: false },
    { type: 'County & Regional Park', label: 'US County & Regional', emoji: '🌿', color: '#5A655E', defaultOn: false },
    { type: 'Canadian National Park', label: 'Canadian National Parks', emoji: '🍁', color: '#B83227', defaultOn: true },
    { type: 'Canadian Provincial / Wild Park', label: 'Canadian Provincial Parks', emoji: '🛶', color: '#3B6E4C', defaultOn: false },
    { type: 'Mexican National Park / Reserve', label: 'Mexican National Parks', emoji: '🌵', color: '#D97724', defaultOn: true },
    { type: 'Central America & Caribbean', label: 'Central America & Caribbean', emoji: '🌴', color: '#1E7D5A', defaultOn: true },
];

export function haversineKm(lat1: number, lng1: number, lat2: number, lng2: number): number {
    const R = 6371;
    const dLat = ((lat2 - lat1) * Math.PI) / 180;
    const dLng = ((lng2 - lng1) * Math.PI) / 180;
    const a =
        Math.sin(dLat / 2) * Math.sin(dLat / 2) +
        Math.cos((lat1 * Math.PI) / 180) *
            Math.cos((lat2 * Math.PI) / 180) *
            Math.sin(dLng / 2) *
            Math.sin(dLng / 2);
    return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

export function findNearestPark(
    lat?: number,
    lng?: number,
    parks: ParkRecord[] = [],
    maxDistKm = 45
): { park: ParkRecord; distKm: number } | null {
    if (lat === undefined || lng === undefined || !parks.length) return null;
    let best: ParkRecord | null = null;
    let bestDist = Infinity;

    for (const p of parks) {
        const d = haversineKm(lat, lng, p.lat, p.lng);
        if (d < bestDist) {
            bestDist = d;
            best = p;
        }
    }
    if (best && bestDist <= maxDistKm) {
        return { park: best, distKm: bestDist };
    }
    return null;
}

export function formatLocationStamp(lat?: number, lng?: number, parks: ParkRecord[] = []): string {
    const match = findNearestPark(lat, lng, parks, 45);
    if (match) {
        return `${match.park.name.toUpperCase()} · ${match.park.state}`;
    }
    if (lat !== undefined && lng !== undefined && (lat !== 0 || lng !== 0)) {
        const ns = lat >= 0 ? 'N' : 'S';
        const ew = lng >= 0 ? 'E' : 'W';
        return `${Math.abs(lat).toFixed(2)}°${ns}, ${Math.abs(lng).toFixed(2)}°${ew}`;
    }
    return 'FIELD OBSERVATION';
}

/**
 * North American Macro-Ecosystem Overlay Regions for the Leaflet Map
 * High-resolution organic multi-vertex ecoregion polygons following real
 * continental coastlines, mountain spines, basins, and river deltas.
 */
export interface EcosystemZone {
    id: EcosystemId;
    regionName: string;
    positions: [number, number][];
}

export const NORTH_AMERICA_BIOME_ZONES: EcosystemZone[] = [
    {
        id: 'forest',
        regionName: 'Eastern & Appalachian Temperate Forest',
        positions: [
            [47.4, -92.1], [47.9, -89.5], [46.8, -84.8], [45.9, -82.4],
            [45.0, -79.5], [45.5, -75.0], [47.2, -70.0], [47.4, -67.8],
            [45.1, -67.1], [44.3, -68.2], [43.6, -70.2], [42.3, -70.9],
            [41.2, -71.8], [40.5, -73.9], [39.3, -74.5], [38.5, -75.1],
            [36.9, -76.0], [35.2, -75.8], [33.9, -78.0], [32.7, -79.9],
            [32.1, -81.1], [32.6, -84.8], [33.2, -88.2], [34.5, -90.5],
            [35.8, -93.8], [37.4, -94.6], [39.1, -94.5], [41.5, -93.6],
            [43.8, -93.2], [45.8, -93.0],
        ],
    },
    {
        id: 'forest',
        regionName: 'Pacific Northwest & Cascade Conifer Forest',
        positions: [
            [50.2, -127.5], [50.6, -124.2], [49.4, -121.0], [48.8, -117.2],
            [47.2, -116.5], [45.6, -118.2], [44.0, -120.8], [41.8, -121.4],
            [39.8, -120.8], [38.5, -122.4], [38.8, -123.6], [40.4, -124.4],
            [42.0, -124.3], [43.8, -124.1], [46.2, -124.0], [47.9, -124.6],
            [48.5, -124.7], [49.3, -126.2],
        ],
    },
    {
        id: 'alpine',
        regionName: 'Rocky Mountain, Sierra & Boreal Cordillera',
        positions: [
            [64.5, -152.0], [65.2, -142.0], [63.8, -132.0], [60.5, -123.5],
            [56.5, -119.5], [53.2, -116.8], [50.4, -114.5], [48.8, -113.2],
            [46.8, -110.2], [44.8, -108.8], [43.2, -107.6], [41.2, -105.6],
            [39.6, -105.1], [37.4, -105.0], [35.6, -105.8], [35.8, -108.2],
            [37.2, -110.5], [38.6, -112.2], [40.8, -112.0], [42.6, -112.8],
            [44.2, -115.6], [46.2, -116.4], [48.8, -117.6], [51.2, -120.5],
            [54.5, -125.0], [58.0, -131.5], [60.2, -139.0], [61.8, -148.5],
        ],
    },
    {
        id: 'meadow',
        regionName: 'Great Plains & Central Tallgrass Prairie',
        positions: [
            [52.2, -113.5], [52.6, -106.0], [50.8, -98.5], [49.0, -95.2],
            [46.5, -94.0], [43.6, -93.4], [41.2, -93.8], [38.8, -94.7],
            [36.4, -95.2], [33.8, -95.8], [31.2, -97.6], [29.4, -99.8],
            [30.5, -102.2], [32.8, -103.5], [35.2, -104.2], [37.4, -104.8],
            [40.2, -105.0], [43.0, -106.8], [45.5, -108.5], [47.8, -111.5],
            [49.8, -113.6],
        ],
    },
    {
        id: 'arid',
        regionName: 'Southwest Canyons, Mojave, Sonoran & Great Basin',
        positions: [
            [42.2, -119.8], [42.0, -115.0], [40.8, -112.2], [38.6, -112.1],
            [37.2, -110.2], [35.6, -108.0], [35.2, -104.5], [32.6, -103.6],
            [30.2, -102.2], [29.0, -103.2], [29.8, -105.8], [31.2, -108.8],
            [31.4, -111.5], [32.2, -114.8], [32.8, -116.8], [34.2, -117.4],
            [35.6, -118.2], [37.5, -118.6], [39.6, -119.9],
        ],
    },
    {
        id: 'wetland',
        regionName: 'Gulf Coast, Everglades & Mississippi Delta Wetlands',
        positions: [
            [34.2, -91.4], [33.1, -88.4], [32.4, -84.6], [32.0, -81.0],
            [30.7, -81.4], [29.2, -80.9], [27.5, -80.2], [25.8, -80.1],
            [24.9, -80.7], [25.2, -81.5], [26.8, -82.3], [28.4, -82.8],
            [29.9, -84.0], [30.4, -86.5], [30.2, -88.8], [29.1, -89.3],
            [29.6, -92.5], [29.3, -94.9], [28.2, -96.8], [26.2, -97.2],
            [27.8, -98.2], [29.8, -96.5], [31.4, -94.2], [33.0, -92.8],
        ],
    },
    {
        id: 'coastal',
        regionName: 'Atlantic & Acadian Tidewater Shelf',
        positions: [
            [46.2, -64.8], [44.8, -62.5], [43.2, -65.2], [41.6, -68.8],
            [39.8, -72.2], [37.5, -74.0], [35.2, -74.6], [33.2, -77.2],
            [31.8, -79.8], [32.4, -80.8], [34.0, -77.9], [35.4, -75.6],
            [37.2, -75.8], [39.2, -74.4], [40.6, -73.7], [41.6, -70.6],
            [43.4, -70.2], [44.4, -68.0], [45.2, -66.8],
        ],
    },
    {
        id: 'coastal',
        regionName: 'Pacific Kelp & Channel Shelf',
        positions: [
            [49.5, -127.8], [48.4, -124.8], [46.2, -124.1], [43.6, -124.2],
            [41.4, -124.2], [39.0, -123.7], [37.4, -122.5], [35.4, -121.0],
            [34.1, -119.3], [32.6, -117.2], [32.2, -119.2], [33.8, -121.2],
            [36.5, -123.4], [40.2, -125.6], [44.5, -125.8], [48.2, -126.8],
        ],
    },
    {
        id: 'taiga',
        regionName: 'Canadian Boreal Shield & Alaska Interior Taiga',
        positions: [
            [64.5, -158.0], [65.8, -142.0], [64.2, -126.0], [61.5, -108.0],
            [58.5, -94.5], [56.2, -82.0], [54.8, -68.0], [52.0, -61.5],
            [48.8, -69.5], [48.2, -82.0], [49.4, -95.0], [52.8, -106.5],
            [55.2, -118.0], [59.8, -126.0], [61.6, -144.0],
        ],
    },
    {
        id: 'tundra',
        regionName: 'Arctic Slope, Nunavut & Hudson Bay Tundra',
        positions: [
            [71.3, -158.0], [70.2, -135.0], [69.5, -108.0], [68.2, -82.0],
            [63.5, -77.0], [60.2, -88.0], [59.4, -96.5], [63.0, -112.0],
            [66.2, -128.0], [67.8, -146.0], [68.6, -162.0],
        ],
    },
    {
        id: 'rainforest',
        regionName: 'Subtropical South Florida & Mesoamerican Canopy',
        positions: [
            [26.2, -81.8], [26.4, -80.1], [25.0, -80.4], [24.6, -81.8],
            [25.4, -81.6],
        ],
    },
];

/* ============================================================
   NORTH AMERICAN STATES, PROVINCES & LOCATION SEARCH HELPERS
   ============================================================ */
export interface RegionRecord {
    name: string;
    code: string;
    country: 'US' | 'CA';
    lat: number;
    lng: number;
    bounds: [[number, number], [number, number]];
}

export const NORTH_AMERICA_REGIONS: RegionRecord[] = [
    { name: 'Alabama', code: 'AL', country: 'US', lat: 32.8067, lng: -86.7911, bounds: [[30.2, -88.5], [35.0, -84.9]] },
    { name: 'Alaska', code: 'AK', country: 'US', lat: 64.2008, lng: -149.4937, bounds: [[54.5, -168.0], [71.3, -130.0]] },
    { name: 'Arizona', code: 'AZ', country: 'US', lat: 34.0489, lng: -111.0937, bounds: [[31.3, -114.8], [37.0, -109.0]] },
    { name: 'Arkansas', code: 'AR', country: 'US', lat: 34.9697, lng: -92.3731, bounds: [[33.0, -94.6], [36.5, -89.6]] },
    { name: 'California', code: 'CA', country: 'US', lat: 36.7783, lng: -119.4179, bounds: [[32.5, -124.4], [42.0, -114.1]] },
    { name: 'Colorado', code: 'CO', country: 'US', lat: 39.5501, lng: -105.7821, bounds: [[37.0, -109.1], [41.0, -102.0]] },
    { name: 'Connecticut', code: 'CT', country: 'US', lat: 41.6032, lng: -73.0877, bounds: [[41.0, -73.7], [42.1, -71.8]] },
    { name: 'Delaware', code: 'DE', country: 'US', lat: 38.9108, lng: -75.5277, bounds: [[38.4, -75.8], [39.8, -75.0]] },
    { name: 'Florida', code: 'FL', country: 'US', lat: 27.6648, lng: -81.5158, bounds: [[24.5, -87.6], [31.0, -80.0]] },
    { name: 'Georgia', code: 'GA', country: 'US', lat: 32.1656, lng: -82.9001, bounds: [[30.4, -85.6], [35.0, -80.8]] },
    { name: 'Hawaii', code: 'HI', country: 'US', lat: 19.8968, lng: -155.5828, bounds: [[18.9, -160.2], [22.2, -154.8]] },
    { name: 'Idaho', code: 'ID', country: 'US', lat: 44.0682, lng: -114.7420, bounds: [[42.0, -117.2], [49.0, -111.0]] },
    { name: 'Illinois', code: 'IL', country: 'US', lat: 40.6331, lng: -89.3985, bounds: [[37.0, -91.5], [42.5, -87.5]] },
    { name: 'Indiana', code: 'IN', country: 'US', lat: 40.2672, lng: -86.1349, bounds: [[37.8, -88.1], [41.8, -84.8]] },
    { name: 'Iowa', code: 'IA', country: 'US', lat: 41.8780, lng: -93.0977, bounds: [[40.4, -96.6], [43.5, -90.1]] },
    { name: 'Kansas', code: 'KS', country: 'US', lat: 39.0119, lng: -98.4842, bounds: [[37.0, -102.1], [40.0, -94.6]] },
    { name: 'Kentucky', code: 'KY', country: 'US', lat: 37.8393, lng: -84.2700, bounds: [[36.5, -89.6], [39.1, -82.0]] },
    { name: 'Louisiana', code: 'LA', country: 'US', lat: 30.9843, lng: -91.9623, bounds: [[29.0, -94.0], [33.0, -89.0]] },
    { name: 'Maine', code: 'ME', country: 'US', lat: 45.2538, lng: -69.4455, bounds: [[43.0, -71.1], [47.5, -66.9]] },
    { name: 'Maryland', code: 'MD', country: 'US', lat: 39.0458, lng: -76.6413, bounds: [[37.9, -79.5], [39.7, -75.0]] },
    { name: 'Massachusetts', code: 'MA', country: 'US', lat: 42.4072, lng: -71.3824, bounds: [[41.2, -73.5], [42.9, -69.9]] },
    { name: 'Michigan', code: 'MI', country: 'US', lat: 44.3148, lng: -85.6024, bounds: [[41.7, -90.4], [48.2, -82.4]] },
    { name: 'Minnesota', code: 'MN', country: 'US', lat: 46.7296, lng: -94.6859, bounds: [[43.5, -97.2], [49.4, -89.5]] },
    { name: 'Mississippi', code: 'MS', country: 'US', lat: 32.3547, lng: -89.3985, bounds: [[30.2, -91.7], [35.0, -88.1]] },
    { name: 'Missouri', code: 'MO', country: 'US', lat: 37.9643, lng: -91.8318, bounds: [[36.0, -95.8], [40.6, -89.1]] },
    { name: 'Montana', code: 'MT', country: 'US', lat: 46.8797, lng: -110.3626, bounds: [[44.4, -116.0], [49.0, -104.0]] },
    { name: 'Nebraska', code: 'NE', country: 'US', lat: 41.4925, lng: -99.9018, bounds: [[40.0, -104.1], [43.0, -95.3]] },
    { name: 'Nevada', code: 'NV', country: 'US', lat: 38.8026, lng: -116.4194, bounds: [[35.0, -120.0], [42.0, -114.0]] },
    { name: 'New Hampshire', code: 'NH', country: 'US', lat: 43.1939, lng: -71.5724, bounds: [[42.7, -72.6], [45.3, -70.7]] },
    { name: 'New Jersey', code: 'NJ', country: 'US', lat: 40.0583, lng: -74.4057, bounds: [[38.9, -75.6], [41.4, -73.9]] },
    { name: 'New Mexico', code: 'NM', country: 'US', lat: 34.5199, lng: -105.8701, bounds: [[31.3, -109.1], [37.0, -103.0]] },
    { name: 'New York', code: 'NY', country: 'US', lat: 43.2994, lng: -74.2179, bounds: [[40.5, -79.8], [45.0, -71.9]] },
    { name: 'North Carolina', code: 'NC', country: 'US', lat: 35.7596, lng: -79.0193, bounds: [[33.8, -84.3], [36.6, -75.5]] },
    { name: 'North Dakota', code: 'ND', country: 'US', lat: 47.5515, lng: -101.0020, bounds: [[45.9, -104.1], [49.0, -96.6]] },
    { name: 'Ohio', code: 'OH', country: 'US', lat: 40.4173, lng: -82.9071, bounds: [[38.4, -84.8], [42.0, -80.5]] },
    { name: 'Oklahoma', code: 'OK', country: 'US', lat: 35.4676, lng: -97.5164, bounds: [[33.6, -103.0], [37.0, -94.4]] },
    { name: 'Oregon', code: 'OR', country: 'US', lat: 43.8041, lng: -120.5542, bounds: [[42.0, -124.6], [46.3, -116.5]] },
    { name: 'Pennsylvania', code: 'PA', country: 'US', lat: 41.2033, lng: -77.1945, bounds: [[39.7, -80.5], [42.3, -74.7]] },
    { name: 'Rhode Island', code: 'RI', country: 'US', lat: 41.5801, lng: -71.4774, bounds: [[41.1, -71.9], [42.0, -71.1]] },
    { name: 'South Carolina', code: 'SC', country: 'US', lat: 33.8361, lng: -81.1637, bounds: [[32.0, -83.4], [35.2, -78.5]] },
    { name: 'South Dakota', code: 'SD', country: 'US', lat: 43.9695, lng: -99.9018, bounds: [[42.5, -104.1], [45.9, -96.4]] },
    { name: 'Tennessee', code: 'TN', country: 'US', lat: 35.5175, lng: -86.5804, bounds: [[35.0, -90.3], [36.7, -81.6]] },
    { name: 'Texas', code: 'TX', country: 'US', lat: 31.9686, lng: -99.9018, bounds: [[25.8, -106.6], [36.5, -93.5]] },
    { name: 'Utah', code: 'UT', country: 'US', lat: 39.3210, lng: -111.0937, bounds: [[37.0, -114.1], [42.0, -109.0]] },
    { name: 'Vermont', code: 'VT', country: 'US', lat: 44.5588, lng: -72.5778, bounds: [[42.7, -73.4], [45.0, -71.5]] },
    { name: 'Virginia', code: 'VA', country: 'US', lat: 37.4316, lng: -78.6569, bounds: [[36.5, -83.7], [39.5, -75.2]] },
    { name: 'Washington', code: 'WA', country: 'US', lat: 47.7511, lng: -120.7401, bounds: [[45.5, -124.8], [49.0, -116.9]] },
    { name: 'West Virginia', code: 'WV', country: 'US', lat: 38.5976, lng: -80.4549, bounds: [[37.2, -82.6], [40.6, -77.7]] },
    { name: 'Wisconsin', code: 'WI', country: 'US', lat: 43.7844, lng: -88.7879, bounds: [[42.5, -92.9], [47.1, -86.8]] },
    { name: 'Wyoming', code: 'WY', country: 'US', lat: 43.0760, lng: -107.2903, bounds: [[41.0, -111.1], [45.0, -104.1]] },
    { name: 'District of Columbia', code: 'DC', country: 'US', lat: 38.9072, lng: -77.0369, bounds: [[38.8, -77.15], [39.0, -76.9]] },
    { name: 'British Columbia', code: 'BC', country: 'CA', lat: 53.7267, lng: -127.6476, bounds: [[48.3, -139.0], [60.0, -114.0]] },
    { name: 'Alberta', code: 'AB', country: 'CA', lat: 53.9333, lng: -116.5765, bounds: [[49.0, -120.0], [60.0, -110.0]] },
    { name: 'Ontario', code: 'ON', country: 'CA', lat: 51.2538, lng: -85.3232, bounds: [[41.7, -95.2], [56.8, -74.3]] },
    { name: 'Quebec', code: 'QC', country: 'CA', lat: 52.9399, lng: -73.5491, bounds: [[45.0, -79.8], [62.5, -57.1]] },
];

export interface PlaceSearchResult {
    id: string;
    kind: 'park' | 'state' | 'county' | 'city';
    name: string;
    subtitle: string;
    stateCode?: string;
    lat: number;
    lng: number;
    bounds?: [[number, number], [number, number]];
    parkRecord?: ParkRecord;
}

export function findStateCodeByNameOrCode(input: string): RegionRecord | undefined {
    const q = input.trim().toLowerCase();
    return NORTH_AMERICA_REGIONS.find(
        (r) => r.name.toLowerCase() === q || r.code.toLowerCase() === q
    );
}

/**
 * Checks whether a species' curated hotspots mention a given park, state, county, or city.
 */
export function speciesMatchesPlace(
    species: SpeciesInfo,
    placeName: string,
    stateCode?: string
): boolean {
    const hotspots = species.hotspots || [];
    if (!hotspots.length) return false;
    const cleanName = placeName
        .replace(/\b(NP|National Park|State Park|County|Parish)\b/gi, '')
        .trim()
        .toLowerCase();

    return hotspots.some((h) => {
        const hl = h.toLowerCase();
        if (cleanName.length > 2 && hl.includes(cleanName)) return true;
        if (stateCode) {
            const sc = stateCode.toUpperCase();
            // Match ", CA" or " CA" at end of hotspot string
            if (
                h.endsWith(`, ${sc}`) ||
                h.includes(`, ${sc} `) ||
                h.includes(`, ${sc},`) ||
                h.includes(`(${sc})`)
            ) {
                return true;
            }
            const region = NORTH_AMERICA_REGIONS.find((r) => r.code === sc);
            if (region && hl.includes(region.name.toLowerCase())) return true;
        }
        return false;
    });
}

/**
 * Returns Tailwind / CSS utility classes for styling any 5+1 Encounter Tier pill.
 */
export function getEncounterTierBadgeClass(tier?: string): string {
    switch (tier) {
        case 'Abundant':
        case 'Familiar':
            return 'bg-[#E6EFEA] text-[#1E4631] border-[#162A20]';
        case 'Sporadic':
            return 'bg-[#DFECF1] text-[#1F4C5E] border-[#162A20]';
        case 'Elusive':
            return 'bg-[#F4DE9B] text-[#7A4B08] border-[#162A20]';
        case 'Scarce':
            return 'bg-[#F5DFD8] text-[#A83820] border-[#C84B31]';
        case 'Wonder':
            return 'tier-wonder-foil text-[#162A20] border-[#162A20]';
        case 'Anomaly':
            return 'tier-anomaly-badge text-[#E9D8FF] border-[#162A20]';
        default:
            return 'bg-[#EAE3D2] text-[#162A20] border-[#162A20]';
    }
}

