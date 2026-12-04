"""Curate authoritative multi-biome ecosystems and empirical GeoAtlas park hotspots for all 100 species.

Syncs identical formatted JSON into both `api/species_config.json` and `frontend/public/species_config.json`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "api"))

from geo_atlas import GEO_ATLAS, _format_peak_months  # noqa: E402

API_CFG_PATH = ROOT / "api" / "species_config.json"
WEB_CFG_PATH = ROOT / "frontend" / "public" / "species_config.json"

BIOME_TABLE: dict[str, tuple[str, list[str]]] = {
    "American Bison": ("meadow", ["meadow", "alpine"]),
    "American Black Bear": ("forest", ["forest", "taiga", "alpine"]),
    "Grizzly Bear": ("alpine", ["alpine", "taiga", "tundra"]),
    "Moose": ("taiga", ["taiga", "wetland", "forest"]),
    "White-tailed Deer": ("forest", ["forest", "meadow"]),
    "Mountain Lion": ("alpine", ["alpine", "forest", "arid"]),
    "Coyote": ("meadow", ["meadow", "arid", "forest"]),
    "Bobcat": ("forest", ["forest", "arid", "meadow"]),
    "Gray Wolf": ("taiga", ["taiga", "tundra", "alpine"]),
    "Raccoon": ("forest", ["forest", "wetland"]),
    "North American Beaver": ("wetland", ["wetland", "forest", "taiga"]),
    "Striped Skunk": ("meadow", ["meadow", "forest"]),
    "Virginia Opossum": ("forest", ["forest", "meadow"]),
    "Eastern Gray Squirrel": ("forest", ["forest"]),
    "Red Fox": ("meadow", ["meadow", "forest", "taiga"]),
    "Bald Eagle": ("wetland", ["wetland", "coastal", "taiga"]),
    "Red-tailed Hawk": ("meadow", ["meadow", "forest", "arid"]),
    "Great Blue Heron": ("wetland", ["wetland", "coastal"]),
    "Wild Turkey": ("forest", ["forest", "meadow"]),
    "Canada Goose": ("wetland", ["wetland", "meadow", "tundra"]),
    "American Alligator": ("wetland", ["wetland", "rainforest"]),
    "Common Box Turtle": ("forest", ["forest", "meadow"]),
    "American Crocodile": ("coastal", ["coastal", "wetland", "rainforest"]),
    "Burmese Python": ("wetland", ["wetland", "rainforest"]),
    "Green Iguana": ("rainforest", ["rainforest", "coastal"]),
    "Argentine Black and White Tegu": ("rainforest", ["rainforest", "wetland"]),
    "Cane Toad": ("rainforest", ["rainforest", "wetland"]),
    "European Starling": ("meadow", ["meadow", "forest"]),
    "House Sparrow": ("meadow", ["meadow", "forest"]),
    "Rock Pigeon": ("meadow", ["meadow", "coastal"]),
    "Monk Parakeet": ("rainforest", ["rainforest", "meadow"]),
    "Wild Boar": ("forest", ["forest", "wetland", "meadow"]),
    "Nutria": ("wetland", ["wetland"]),
    "Elk": ("alpine", ["alpine", "taiga", "meadow"]),
    "Pronghorn": ("meadow", ["meadow", "arid"]),
    "Northern Cardinal": ("forest", ["forest", "meadow"]),
    "American Bullfrog": ("wetland", ["wetland"]),
    "Gila Monster": ("arid", ["arid"]),
    "Nine-banded Armadillo": ("forest", ["forest", "meadow", "rainforest"]),
    "Bighorn Sheep": ("alpine", ["alpine", "arid"]),
    "North American River Otter": ("wetland", ["wetland", "coastal", "taiga"]),
    "Polar Bear": ("tundra", ["tundra", "coastal"]),
    "Arctic Fox": ("tundra", ["tundra"]),
    "Caribou": ("tundra", ["tundra", "taiga"]),
    "Thinhorn Sheep": ("alpine", ["alpine", "tundra"]),
    "Muskox": ("tundra", ["tundra"]),
    "Wolverine": ("taiga", ["taiga", "tundra", "alpine"]),
    "Spotted Salamander": ("forest", ["forest", "wetland"]),
    "Eastern Newt": ("wetland", ["wetland", "forest"]),
    "Eastern Hellbender": ("wetland", ["wetland", "forest"]),
    "Snowy Owl": ("tundra", ["tundra", "coastal", "meadow"]),
    "Peregrine Falcon": ("coastal", ["coastal", "alpine", "arid"]),
    "Barn Owl": ("meadow", ["meadow", "arid"]),
    "Ring-necked Pheasant": ("meadow", ["meadow"]),
    "Mute Swan": ("wetland", ["wetland", "coastal"]),
    "Brown Anole": ("rainforest", ["rainforest", "forest"]),
    "Nile Monitor": ("wetland", ["wetland", "rainforest"]),
    "Axis Deer": ("meadow", ["meadow", "forest"]),
    "Blue Jay": ("forest", ["forest"]),
    "Harbor Seal": ("coastal", ["coastal"]),
    "California Sea Lion": ("coastal", ["coastal"]),
    "Walrus": ("coastal", ["coastal", "tundra"]),
    "Northern Elephant Seal": ("coastal", ["coastal"]),
    "Great Horned Owl": ("forest", ["forest", "meadow", "arid"]),
    "Veiled Chameleon": ("rainforest", ["rainforest", "forest"]),
    "Tokay Gecko": ("rainforest", ["rainforest", "forest"]),
    "Eastern Chipmunk": ("forest", ["forest"]),
    "Osprey": ("wetland", ["wetland", "coastal"]),
    "Brown Pelican": ("coastal", ["coastal"]),
    "Western Diamondback Rattlesnake": ("arid", ["arid", "meadow"]),
    "Common Garter Snake": ("meadow", ["meadow", "wetland", "forest"]),
    "Eastern Copperhead": ("forest", ["forest"]),
    "Domestic Cat": ("meadow", ["meadow", "forest"]),
    "Domestic Dog": ("meadow", ["meadow", "forest"]),
    "Common Snapping Turtle": ("wetland", ["wetland"]),
    "Painted Turtle": ("wetland", ["wetland"]),
    "Eastern Cottontail": ("meadow", ["meadow", "forest"]),
    "American Mink": ("wetland", ["wetland", "forest", "taiga"]),
    "Black-tailed Prairie Dog": ("meadow", ["meadow"]),
    "North American Porcupine": ("forest", ["forest", "taiga"]),
    "Jaguar": ("rainforest", ["rainforest", "arid"]),
    "Eastern Fox Squirrel": ("forest", ["forest", "meadow"]),
    "American Red Squirrel": ("taiga", ["taiga", "forest"]),
    "Groundhog": ("meadow", ["meadow", "forest"]),
    "Yellow-bellied Marmot": ("alpine", ["alpine"]),
    "Desert Tortoise": ("arid", ["arid"]),
    "Rhesus Macaque": ("rainforest", ["rainforest", "wetland"]),
    "American Badger": ("meadow", ["meadow", "arid"]),
    "American Marten": ("taiga", ["taiga", "alpine"]),
    "Ocelot": ("rainforest", ["rainforest", "arid"]),
    "Gemsbok": ("arid", ["arid"]),
    "Gray Fox": ("forest", ["forest", "arid"]),
    "Black-footed Ferret": ("meadow", ["meadow"]),
    "Sea Otter": ("coastal", ["coastal"]),
    "American Flamingo": ("coastal", ["coastal", "wetland", "rainforest"]),
    "Green Anole": ("forest", ["forest", "rainforest", "wetland"]),
    "Whooping Crane": ("wetland", ["wetland", "coastal"]),
    "Mountain Goat": ("alpine", ["alpine"]),
    "Snowshoe Hare": ("taiga", ["taiga", "forest"]),
    "Mallard": ("wetland", ["wetland"]),
}

EXPLICIT_HOTSPOTS: dict[str, list[str]] = {
    "American Bison": [
        "Yellowstone National Park, WY",
        "Badlands National Park, SD",
        "Theodore Roosevelt National Park, ND",
    ],
    "Coyote": [
        "Yellowstone National Park, WY",
        "Great Smoky Mountains National Park, TN",
        "Joshua Tree National Park, CA",
    ],
    "Walrus": [
        "Togiak National Wildlife Refuge, AK",
        "Cape Krusenstern National Monument, AK",
        "Bering Land Bridge National Preserve, AK",
    ],
}

PLACEHOLDER_FRAGMENTS = ("natural reserves", "suburban areas", "everywhere in")
PREFERRED_PARK_TYPES = (
    "national park",
    "canadian national park",
    "wildlife refuge",
    "national forest",
    "state park",
)

FIELD_FACTS: dict[str, tuple[str, list[str]]] = {
    "American Bison": (
        "Diurnal",
        [
            "North America's heaviest land mammal, with bulls weighing up to 2,000 pounds.",
            "Can sprint up to 35 mph and pivot quickly despite its massive shoulders.",
            "Wallowing in dry dust bowls coats fur to deter biting insects.",
        ],
    ),
    "American Black Bear": (
        "Crepuscular",
        [
            "Coat colors range from jet black to cinnamon, blond, and rare glacier blue-gray.",
            "Strong curved claws let adults and cubs climb tall trees in seconds.",
            "Remember productive berry patches and nut groves across decades of foraging.",
        ],
    ),
    "Grizzly Bear": (
        "Crepuscular",
        [
            "Recognized by a prominent muscular shoulder hump used for digging roots and dens.",
            "Serrated front claws grow up to 4 inches long for excavating marmots.",
            "Gain hundreds of pounds in autumn hyperphagia before winter denning.",
        ],
    ),
    "Moose": (
        "Crepuscular",
        [
            "The largest member of the deer family; bulls regrow antlers spanning 6 feet wide.",
            "Dive up to 18 feet underwater to graze aquatic pondweed in summer.",
            "Hollow winter guard hairs trap insulating air for subzero survival.",
        ],
    ),
    "White-tailed Deer": (
        "Crepuscular",
        [
            "Flashes a bright white tail underside as an alarm flag when startled.",
            "Fawns are born nearly scentless with camouflaged spots for their first months.",
            "Four-chambered stomachs allow browsing tough winter twigs and acorns.",
        ],
    ),
    "Mountain Lion": (
        "Crepuscular",
        [
            "Can leap 18 feet vertically into trees and over 40 feet horizontally in one bound.",
            "Unable to roar, adults communicate with eerie whistles, purrs, and chirps.",
            "Caches large prey beneath leaves and pine needles to feed over several days.",
        ],
    ),
    "Coyote": (
        "Crepuscular",
        [
            "Yips and howls create a chorus effect that makes a pair sound like a full pack.",
            "Highly adaptable omnivores thriving from desert washes to urban greenbelts.",
            "Often hunt alongside badgers, catching rodents that flee from underground.",
        ],
    ),
    "Bobcat": (
        "Crepuscular",
        [
            "Named for its short, bobbed tail tipped with white above and black underneath.",
            "Prominent facial ruffs funnel faint rustling sounds from prey into tufted ears.",
            "Territorial ambush hunters patrolling rugged rock ledges and thickets.",
        ],
    ),
    "Gray Wolf": (
        "Crepuscular",
        [
            "Cooperative packs coordinate hunts using vocal howls audible several miles away.",
            "Huge webbed paws act like snowshoes across deep northern powder.",
            "Reintroductions restore riverside willows by keeping elk herds on the move.",
        ],
    ),
    "Raccoon": (
        "Nocturnal",
        [
            "Sensitive front paws contain four times more sensory receptors than hind feet.",
            "Wetting food items softens outer shells and sharpens tactile nerve signals.",
            "Agile hind ankles rotate 180 degrees so they can climb down trees headfirst.",
        ],
    ),
    "North American Beaver": (
        "Crepuscular",
        [
            "Continuously growing incisors are reinforced with iron-rich orange enamel.",
            "Transparent eyelids act as swim goggles while hauling branches underwater.",
            "Dammed ponds create rich wetland nurseries for amphibians, trout, and waterfowl.",
        ],
    ),
    "Striped Skunk": (
        "Nocturnal",
        [
            "Before spraying, skunks warn threats by stamping front feet and arching tails.",
            "Their sulfur-based spray is accurate up to 10 feet and deters bears.",
            "Dig conical pits across lawns and meadows while foraging for beetle grubs.",
        ],
    ),
    "Virginia Opossum": (
        "Nocturnal",
        [
            "North America's only native marsupial, raising tiny joeys inside a warm pouch.",
            "Prehensile tail helps steady climbs along thin branches and carry nesting leaves.",
            "Naturally resistant to snake venom and clears thousands of ticks each season.",
        ],
    ),
    "Eastern Gray Squirrel": (
        "Diurnal",
        [
            "Caches thousands of acorns individually using spatial memory to recover most.",
            "Forgotten buried nuts regenerate oak and hickory forests across eastern parks.",
            "Fluffy tail acts as a parachute during 15-foot leaps and a warm winter blanket.",
        ],
    ),
    "Red Fox": (
        "Crepuscular",
        [
            "Detects Earth's magnetic field to gauge high-arcing snow dives onto hidden mice.",
            "Distinguished in any color morph by a bright white tail tip.",
            "Retractable claw grips help scale sloping tree trunks to rest or scout.",
        ],
    ),
    "Bald Eagle": (
        "Diurnal",
        [
            "Builds the largest tree nests in North America, reusing sites for decades.",
            "Full white head and tail plumage appear only at 4 to 5 years of age.",
            "Locking talon tendons let eagles grip slick salmon firmly in midflight.",
        ],
    ),
    "Red-tailed Hawk": (
        "Diurnal",
        [
            "Its raspy descending scream is the signature raptor call heard across cinema.",
            "Eyesight resolves small rodents clearly from over a hundred feet aloft.",
            "Patrols highway edges and open prairie edges from high utility perches.",
        ],
    ),
    "Great Blue Heron": (
        "Diurnal",
        [
            "Special chest powder-down feathers crumble into powder to wipe off fish slime.",
            "An S-curved neck snaps forward like a coiled spring to spear fish.",
            "Nests high in wetland treetop colonies called rookeries.",
        ],
    ),
    "Wild Turkey": (
        "Diurnal",
        [
            "Despite their heavy build, turkeys burst into flight at speeds near 50 mph.",
            "Roosts high on forest branches at dusk to stay safe from nighttime predators.",
            "Males change bare head colors between red, white, and blue within seconds.",
        ],
    ),
    "Canada Goose": (
        "Diurnal",
        [
            "Flying in a V formation boosts flock range by cutting wind drag for followers.",
            "Strong pair bonds often last for life, with both parents guarding goslings.",
            "Stops over at coastal estuaries and wetlands during 2,000-mile migrations.",
        ],
    ),
    "American Alligator": (
        "Crepuscular",
        [
            "Egg nest temperature determines hatchling sex: warmer nests yield more males.",
            "Digs deep wetland gator holes that hold water for wildlife during dry spells.",
            "Replaces worn conical teeth continuously throughout life, cycling thousands.",
        ],
    ),
    "Common Box Turtle": (
        "Diurnal",
        [
            "A hinged lower shell snaps completely shut to seal head and legs from predators.",
            "Many wild individuals remain within a few acres for lifespans past 50 years.",
            "Tolerates toxic forest mushrooms, making its flesh unpalatable to attackers.",
        ],
    ),
    "American Crocodile": (
        "Nocturnal",
        [
            "Unlike alligators, a large fourth lower tooth stays visible when the jaw closes.",
            "Specialized tongue glands excrete excess salt for coastal mangrove living.",
            "Much shyer than alligators, inhabiting brackish South Florida lagoons and bays.",
        ],
    ),
    "Burmese Python": (
        "Nocturnal",
        [
            "Heat-sensing pits along the upper lip detect warm-blooded prey in pitch darkness.",
            "An invasive South Florida apex predator capable of swimming miles in marsh water.",
            "Reversible metabolic shifts triple heart and gut size when digesting big meals.",
        ],
    ),
    "Green Iguana": (
        "Diurnal",
        [
            "A translucent third eye atop the head senses overhead shadows from hawks.",
            "Drops abruptly from canal trees into water to swim away from danger.",
            "Cold snaps below 45°F temporarily stun basking iguanas into torpor.",
        ],
    ),
    "Argentine Black and White Tegu": (
        "Diurnal",
        [
            "Capable of raising body temperature up to 18°F above ambient air during breeding.",
            "Intelligent opportunistic foragers that raid ground-nesting bird and reptile eggs.",
            "Established as an invasive species in southern and central Florida habitats.",
        ],
    ),
    "Cane Toad": (
        "Nocturnal",
        [
            "Large shoulder glands secrete potent bufotoxin that can fatally poison pets.",
            "Feeds aggressively on anything small enough to swallow, from beetles to frogs.",
            "Adults often congregate under porch and street lights for easy insect meals.",
        ],
    ),
    "European Starling": (
        "Diurnal",
        [
            "Wheel in synchronized aerial murmurations of thousands of birds at dusk.",
            "Skilled vocal mimics capable of copying hawks, frogs, and mechanical chimes.",
            "All North American birds descend from roughly 100 released in New York in 1890.",
        ],
    ),
    "House Sparrow": (
        "Diurnal",
        [
            "Takes frequent dust baths to strip excess oil and parasites from feathers.",
            "Introduced in the 1850s and now closely tied to towns, barns, and parks.",
            "Males sport larger black throat bibs as a badge of social dominance.",
        ],
    ),
    "Rock Pigeon": (
        "Diurnal",
        [
            "Produces nutrient-rich crop milk to feed squabs during their first week.",
            "Detects infrasound and geomagnetic cues to navigate hundreds of miles home.",
            "Sips water continuously by suction rather than tilting the head back.",
        ],
    ),
    "Monk Parakeet": (
        "Diurnal",
        [
            "Unique among parrots for weaving giant multi-chamber stick condominium nests.",
            "Insulated communal twig nests help escaped colonies survive northern winters.",
            "Forms noisy green flocks along palm boulevards and coastal parks.",
        ],
    ),
    "Wild Boar": (
        "Nocturnal",
        [
            "Uses a tough disk-shaped snout to overturn forest turf in search of roots.",
            "Dense coats and thick shoulder shields protect boars in dense thorn thickets.",
            "Reproduces rapidly, creating severe erosion in Appalachian and Gulf ecosystems.",
        ],
    ),
    "Nutria": (
        "Crepuscular",
        [
            "Bright orange self-sharpening incisors chew through wetland marsh reeds nonstop.",
            "Webbed hind feet make them swift swimmers along coastal bayous and ponds.",
            "Heavy grazing strips root mats, accelerating marsh loss along the Gulf Coast.",
        ],
    ),
    "Elk": (
        "Crepuscular",
        [
            "Bulls bugle across alpine meadows each autumn in calls audible miles away.",
            "Antlers can grow an inch per day in summer velvet, fueled by mineral intake.",
            "Ivory-like upper canine teeth called ivories grow in both stags and cows.",
        ],
    ),
    "Pronghorn": (
        "Diurnal",
        [
            "Fastest land mammal in the Western Hemisphere, cruising above 50 mph.",
            "Oversized windpipe, heart, and lungs deliver huge oxygen bursts on open plains.",
            "Sheds outer horn sheaths annually around a permanent bony core.",
        ],
    ),
    "Northern Cardinal": (
        "Diurnal",
        [
            "Unlike most songbirds, both male and female cardinals sing complex melodies.",
            "Brilliant crimson feathers come from carotenoid pigments in berries and seeds.",
            "Does not migrate, brightening snowy woodland feeders all winter long.",
        ],
    ),
    "American Bullfrog": (
        "Nocturnal",
        [
            "Males emit deep bass jug-o-rum calls that carry half a mile across ponds.",
            "Tadpoles often overwinter twice before metamorphosing into giant adults.",
            "Ambush predators known to eat insects, mice, small turtles, and other frogs.",
        ],
    ),
    "Gila Monster": (
        "Diurnal",
        [
            "Stores backup fat inside a thick striped tail to survive lean desert seasons.",
            "Venomous grooved lower teeth deliver toxin as it chews firmly onto prey.",
            "Spends over 90% of its life sheltered in cool desert burrows.",
        ],
    ),
    "Nine-banded Armadillo": (
        "Crepuscular",
        [
            "Identical quadruplets are born in almost every litter from a single fertilized egg.",
            "Can gulp air to float across creeks or hold its breath to walk along stream beds.",
            "Startled armadillos leap straight upward three to four feet before bolting.",
        ],
    ),
    "Bighorn Sheep": (
        "Diurnal",
        [
            "Rams clash horns at combined speeds near 40 mph cushioned by honeycombed skulls.",
            "Split rubbery hooves grip narrow granite ledges only two inches wide.",
            "Annual growth rings on spiraling horns reveal a ram's age.",
        ],
    ),
    "North American River Otter": (
        "Crepuscular",
        [
            "Dense oiled fur of over 50,000 hairs per square inch keeps cold water out.",
            "Slides down muddy riverbanks and snow slopes repeatedly for travel and play.",
            "Sensitive facial whiskers detect fish turbulence inside murky water.",
        ],
    ),
    "Polar Bear": (
        "Diurnal",
        [
            "Hollow clear guard hairs scatter light to look white over heat-absorbing black skin.",
            "Can swim continuously across open Arctic water for days searching for sea ice.",
            "Detects seal breathing holes buried beneath three feet of wind-packed snow.",
        ],
    ),
    "Arctic Fox": (
        "Diurnal",
        [
            "Seasonal molts shift coats from slate-brown in summer to pure white in winter.",
            "Thick fur coats even the paw pads, letting them tread across sea ice comfortably.",
            "Follows polar bears across tundra and pack ice to scavenge leftover seals.",
        ],
    ),
    "Caribou": (
        "Diurnal",
        [
            "The only deer species where both bulls and cows regularly grow antlers.",
            "Hollow-scooped hooves act as paddles in rivers and shovels for lichen under snow.",
            "Barren-ground herds undertake the longest terrestrial migrations on Earth.",
        ],
    ),
    "Thinhorn Sheep": (
        "Diurnal",
        [
            "Encompasses snowy-white Dall sheep and dark slate-colored Stone sheep of the north.",
            "Grazes steep subarctic alpine ridges where wolves cannot easily pursue.",
            "Amber horns flare into wide translucent curls on mature northern rams.",
        ],
    ),
    "Muskox": (
        "Diurnal",
        [
            "Downy qiviut underwool is eight times warmer than sheep wool by weight.",
            "Adults form an outward-facing horn ring around calves when wolves approach.",
            "An Ice Age survivor adapted to windswept high-Arctic tundra.",
        ],
    ),
    "Wolverine": (
        "Diurnal",
        [
            "Covers up to 15 miles a day across rugged snowy mountains with ease.",
            "Massive jaws crush frozen caribou bones and antlers buried in avalanches.",
            "Huge flat furry paws distribute weight across deep mountain snowpack.",
        ],
    ),
    "Spotted Salamander": (
        "Nocturnal",
        [
            "Emerges en masse during warm early-spring rains to breed in vernal pools.",
            "Egg masses host symbiotic green algae that supply embryos with extra oxygen.",
            "Bright yellow dorsal spots warn predators of mildly toxic skin secretions.",
        ],
    ),
    "Eastern Newt": (
        "Diurnal",
        [
            "Passes through a bright orange land-dwelling red eft phase for up to seven years.",
            "Vibrant eft coloration advertises potent tetrodotoxin skin defenses.",
            "Returns to woodland ponds as an olive-green adult with keeled swimming tail.",
        ],
    ),
    "Eastern Hellbender": (
        "Nocturnal",
        [
            "North America's largest salamander, reaching over two feet in cool stony rivers.",
            "Frilled skin folds absorb dissolved oxygen directly from fast, clean currents.",
            "Bioindicator species whose presence signals healthy unpolluted mountain streams.",
        ],
    ),
    "Snowy Owl": (
        "Diurnal",
        [
            "Unlike most owls, hunts primarily by daylight across open tundra and dunes.",
            "Dense feathering blankets legs and toes down to the curved black talons.",
            "Irruptive winters send young owls south to coastal beaches and Great Lakes shores.",
        ],
    ),
    "Peregrine Falcon": (
        "Diurnal",
        [
            "Fastest animal on Earth, diving in hunting stoops exceeding 200 mph.",
            "Cones inside nostrils break high-speed airflow so it can breathe mid-dive.",
            "Nests equally well on high sea cliffs, canyon ledges, and tall city bridges.",
        ],
    ),
    "Barn Owl": (
        "Nocturnal",
        [
            "Heart-shaped facial disk funnels faint mouse rustles asymmetrically to each ear.",
            "Can pinpoint and strike hidden vole prey in absolute darkness by sound alone.",
            "Serrated wing leading edges silence wingbeats over open pastures.",
        ],
    ),
    "Ring-necked Pheasant": (
        "Diurnal",
        [
            "Native to Asia, now naturalized across North American grasslands and farm hedgerows.",
            "Roosters deliver a sharp double squawk followed by loud wing-fluttering beats.",
            "Prefers sprinting through dense tallgrass cover before bursting into flight.",
        ],
    ),
    "Mute Swan": (
        "Diurnal",
        [
            "Curved S-neck and orange-red bill with a black basal knob mark adults.",
            "Aggressively defends wetland nesting territories by busking arched wings.",
            "Upends head-first to pull submerged pond weeds up to three feet deep.",
        ],
    ),
    "Brown Anole": (
        "Diurnal",
        [
            "Rapidly extends an orange-red throat dewlap to claim sun-warmed fence posts.",
            "Sticky toe pads hold millions of microscopic hairs for climbing slick leaves.",
            "Highly successful introduced lizard now abundant across Florida yards.",
        ],
    ),
    "Nile Monitor": (
        "Diurnal",
        [
            "Strong laterally flattened tail acts as a rudder through brackish South Florida canals.",
            "Capable predator that raids burrowing owl, gopher tortoise, and sea turtle nests.",
            "Can remain submerged underwater for well over half an hour.",
        ],
    ),
    "Axis Deer": (
        "Crepuscular",
        [
            "Retains crisp white fawn spots across a golden-rufous coat throughout adulthood.",
            "Introduced from India to Texas and Hawaii ranchlands in the 1930s.",
            "Often associates beneath trees where monkeys or birds drop ripe fruit.",
        ],
    ),
    "Blue Jay": (
        "Diurnal",
        [
            "Bright blue plumage comes from light-scattering feather structures, not blue pigment.",
            "Frequently mimics red-shouldered and red-tailed hawk screams to scatter competitors.",
            "Buried caches help spread oak acorns far beyond parent woodland groves.",
        ],
    ),
    "Harbor Seal": (
        "Diurnal",
        [
            "Hauls out on tidal sandbars and kelp rocks in relaxed banana-shaped poses.",
            "Lacks external ear flaps and bounces forward on its belly using short flippers.",
            "Large dark eyes gather dim light cleanly during deep coastal dives.",
        ],
    ),
    "California Sea Lion": (
        "Diurnal",
        [
            "Distinctive barking chorus echoes across Pacific piers and rocky breakwaters.",
            "Rotates hind flippers forward to walk and climb up steep coastal jetties.",
            "Swims in dynamic bursts over 20 mph chasing schooling squid and sardines.",
        ],
    ),
    "Walrus": (
        "Diurnal",
        [
            "Elongated ivory tusks serve as ice picks for hauling heavy bodies onto floes.",
            "Sensitive whisker beds feel out buried clams along murky Arctic seafloors.",
            "Air sacs under the throat let sleeping walruses float upright at sea.",
        ],
    ),
    "Northern Elephant Seal": (
        "Diurnal",
        [
            "Bulls inflate bulbous snouts to amplify booming territorial bellows across beaches.",
            "Routinely dives deeper than 4,000 feet for over an hour hunting deep squid.",
            "Molts an entire outer layer of skin and fur in one dramatic annual haul-out.",
        ],
    ),
    "Great Horned Owl": (
        "Nocturnal",
        [
            "Talon crushing grip exerts over 300 pounds per square inch on large prey.",
            "Prominent ear tufts are purely display feathers, not true ears.",
            "One of the few wild predators capable of taking striped skunks regularly.",
        ],
    ),
    "Veiled Chameleon": (
        "Diurnal",
        [
            "Ballistic tongue shoots out faster than the human eye can track to snag insects.",
            "Conical eyes rotate independently, giving near 360-degree visual awareness.",
            "Reaches trees and backyard citrus groves across parts of southern Florida.",
        ],
    ),
    "Tokay Gecko": (
        "Nocturnal",
        [
            "Named for its loud territorial to-kay bark echoing across humid walls at night.",
            "Adhesive toe pads stick effortlessly to vertical glass without sticky secretions.",
            "Fierce insectivore thriving in warm subtropical Florida neighborhoods.",
        ],
    ),
    "Eastern Chipmunk": (
        "Diurnal",
        [
            "Stretchable cheek pouches expand to carry dozens of acorns per trip underground.",
            "Excavates neat burrow entrances with zero dirt mound by carrying soil away.",
            "Enters winter torpor inside burrows stuffed with pounds of stored nuts.",
        ],
    ),
    "Osprey": (
        "Diurnal",
        [
            "Reversible outer toe rotates backward to grip slippery trout two-by-two in talons.",
            "Aligns caught fish head-first in flight to cut aerodynamic wind resistance.",
            "Relies strictly on live fish, nesting atop channel markers and coastal snags.",
        ],
    ),
    "Brown Pelican": (
        "Diurnal",
        [
            "Plunge-dives dramatically from 60 feet aloft, scooping up gallons of fish water.",
            "Air sacs beneath breast skin cushion high-speed impact with ocean waves.",
            "Strains seawater cleanly through the bill edges before swallowing fish whole.",
        ],
    ),
    "Western Diamondback Rattlesnake": (
        "Crepuscular",
        [
            "Adds a new hollow keratin rattle segment with every skin molt throughout life.",
            "Infrared pit organs between eye and nostril map warm rodent trails in darkness.",
            "Coils along desert boulders and canyon trails to warm up in mild sun.",
        ],
    ),
    "Common Garter Snake": (
        "Diurnal",
        [
            "Thousands gather in limestone sinkhole dens across Manitoba each spring.",
            "Produces mild saliva toxin and resists deadly newt skin poisons.",
            "Bears dozens of live young rather than laying leathery eggs.",
        ],
    ),
    "Eastern Copperhead": (
        "Crepuscular",
        [
            "Hourglass-shaped crossbands blend invisibly into dry autumn oak leaf litter.",
            "Young copperheads sport bright sulfur-yellow tails used to lure frogs.",
            "Relies on stillness first when approached, vibrating tails sharply in dry leaves.",
        ],
    ),
    "Domestic Cat": (
        "Crepuscular",
        [
            "Flexible collarbones let cats squeeze cleanly through any gap their head fits.",
            "Specialized tongue papillae comb fur and strip meat cleanly off small prey.",
            "Keeping cats indoors protects billions of native songbirds and lizards yearly.",
        ],
    ),
    "Domestic Dog": (
        "Diurnal",
        [
            "Olfactory bulb covers roughly 300 million scent receptors across canine breeds.",
            "Shared thousands of years of trail companionship across diverse human habitats.",
            "Leashing dogs in parks prevents stress to nesting shorebirds and deer.",
        ],
    ),
    "Common Snapping Turtle": (
        "Diurnal",
        [
            "Cannot tuck fully into its shell, defending itself on land with swift lunges.",
            "Rests calmly in shallow pond muck with only nostrils and eyes above water.",
            "Can breathe minimally underwater through vascular throat membranes while brumating.",
        ],
    ),
    "Painted Turtle": (
        "Diurnal",
        [
            "Stacks neatly on sunlit pond logs, absorbing warmth for digestion and basking.",
            "Cold-tolerant hatchlings freeze lightly inside shallow winter nests and thaw alive.",
            "Red and yellow carapace markings identify eastern, midland, and western forms.",
        ],
    ),
    "Eastern Cottontail": (
        "Crepuscular",
        [
            "Zigzags sharply in short bursts to break pursuit by hawks and foxes.",
            "Flashes a snowy white powder-puff tail while bounding into briar cover.",
            "Freezes motionless in clover lawns relying on camouflage until almost stepped on.",
        ],
    ),
    "American Mink": (
        "Nocturnal",
        [
            "Glossy chocolate fur stays sleek and water-repellent during icy stream dives.",
            "Agile semi-aquatic hunters stalking crayfish, frogs, muskrats, and shore fish.",
            "Marks riverside boulders with strong musky scent glands along territory lines.",
        ],
    ),
    "Black-tailed Prairie Dog": (
        "Diurnal",
        [
            "Calls encode specific predator shape, size, color, and travel speed to neighbors.",
            "Raised volcano-rim burrow mounds pull cooling breezes smoothly underground.",
            "Keystone grazer supporting burrowing owls, hawks, and black-footed ferrets.",
        ],
    ),
    "North American Porcupine": (
        "Nocturnal",
        [
            "Carries roughly 30,000 barbed quills coated with natural antibacterial fatty acids.",
            "Craves salt strongly, famously gnawing sweaty wooden tool handles and boots.",
            "Clambers patiently up conifers to strip sweet inner cambium bark in winter.",
        ],
    ),
    "Jaguar": (
        "Crepuscular",
        [
            "Possesses the strongest relative bite force among big cats, piercing turtle shells.",
            "Rare wandering males from Mexico occasionally patrol southern Arizona sky islands.",
            "Distinctive dark rosettes hold small central spots unlike any African leopard.",
        ],
    ),
    "Eastern Fox Squirrel": (
        "Diurnal",
        [
            "North America's largest tree squirrel, favoring open savanna oaks and park edges.",
            "Coat patterns vary sharply from rusty orange-bellied gray to silver or solid black.",
            "Balances confidently along thin oak branches gathering hickory nuts.",
        ],
    ),
    "American Red Squirrel": (
        "Diurnal",
        [
            "Scolds intruders with loud rattling buzzes from spruce-cone middens.",
            "Defends central pinecone hoards containing thousands of stored winter seeds.",
            "Roughly half the size of gray squirrels with crisp white eye rings.",
        ],
    ),
    "Groundhog": (
        "Diurnal",
        [
            "True deep hibernator whose heart rate plunges from 80 beats to 5 per minute.",
            "Multi-exit hillside tunnels provide escape routes and shelter foxes later.",
            "Whistles sharply before diving down burrows, earning the name whistle-pig.",
        ],
    ),
    "Yellow-bellied Marmot": (
        "Diurnal",
        [
            "Spends nearly eight months hibernating beneath alpine talus snowdrifts.",
            "Posts sentries atop sunlit boulders to chirp warnings when golden eagles pass.",
            "Basks spread-eagle on granite rocks each morning after freezing mountain nights.",
        ],
    ),
    "Desert Tortoise": (
        "Diurnal",
        [
            "Excavates deep cooling tunnels spanning up to 30 feet underground in hardpan.",
            "Stores months of precious desert rainwater inside an expandable bladder.",
            "Spends nearly 95% of the year underground avoiding scorching Mojave heat.",
        ],
    ),
    "Rhesus Macaque": (
        "Diurnal",
        [
            "Small troop thrives along Florida's Silver River cypress swamps after 1930s release.",
            "Skilled swimmers that leap from cypress limbs cleanly across river bends.",
            "Communicates hierarchy with rapid silent lip-smacks and brow flashes.",
        ],
    ),
    "American Badger": (
        "Nocturnal",
        [
            "Plows straight into hard prairie dirt with massive curved foreclaws chasing gophers.",
            "Loose tough neck hide lets a cornered badger twist around inside its skin.",
            "Frequently teams up alongside coyotes to trap escaping ground squirrels.",
        ],
    ),
    "American Marten": (
        "Crepuscular",
        [
            "Slender golden-throated tree weasel that chases red squirrels through spruce crowns.",
            "Large furry paws support agile winter travel over soft deep snowpack.",
            "Denning sites depend on old-growth snags and fallen hollow conifer logs.",
        ],
    ),
    "Ocelot": (
        "Nocturnal",
        [
            "Endangered wild cat with chain-like coat spots persisting in dense Texas thornscrub.",
            "Fewer than 100 wild ocelots remain north of the Rio Grande in coastal thickets.",
            "Nimble climbers that hunt rats, rabbits, and birds cleanly under brush canopies.",
        ],
    ),
    "Gemsbok": (
        "Diurnal",
        [
            "Blood vessels cool hot arterial blood inside the nasal sinus before reaching brain.",
            "Straight spear-like horns up to three feet long deter lions and desert predators.",
            "Introduced to New Mexico's Tularosa Basin grasslands in the late 1960s.",
        ],
    ),
    "Gray Fox": (
        "Nocturnal",
        [
            "One of the only canines on Earth able to scale vertical tree trunks easily.",
            "Semi-retractable hooked claws help grip rough oak bark and dodge coyotes.",
            "Salt-and-pepper pelage sports a bold black stripe running down the tail top.",
        ],
    ),
    "Black-footed Ferret": (
        "Nocturnal",
        [
            "Once declared extinct in the wild until 18 survivors were found in Wyoming.",
            "Depends almost exclusively on prairie dog towns for both food and burrow shelter.",
            "Elongated slim body slips through underground tunnels chasing sleeping prey.",
        ],
    ),
    "Sea Otter": (
        "Diurnal",
        [
            "Boasts the densest fur on Earth, packing up to one million hairs per square inch.",
            "Cracks hard clams on chest anvils using favorite stones tucked in armpit pouches.",
            "Wraps inside floating kelp fronds while sleeping so tides never drift them offshore.",
        ],
    ),
    "American Flamingo": (
        "Diurnal",
        [
            "Pink hue comes from pigments in brine shrimp and algae strained by its bill.",
            "Balances gracefully on one tucked leg to cut body heat loss in cool flats.",
            "Hurricane winds periodically sweep Caribbean flamingos onto South Florida bays.",
        ],
    ),
    "Green Anole": (
        "Diurnal",
        [
            "Shifts between vibrant emerald green and warm bark brown depending on temperature.",
            "Males inflate bright pink throat fans during spring push-up territory displays.",
            "Often perches high in foliage while invasive brown anoles occupy lower ground.",
        ],
    ),
    "Whooping Crane": (
        "Diurnal",
        [
            "Tallest bird in North America, standing five feet tall with a seven-foot wingspan.",
            "Rebounded from just 15 wild migrating individuals in 1941 through strict protection.",
            "Coiled windpipes inside the breastbone produce trumpeting bugles audible two miles away.",
        ],
    ),
    "Mountain Goat": (
        "Diurnal",
        [
            "Cloven hooves combine hard rim edges with grippy concave pads for sheer ice.",
            "Shaggy double wool coat sheds wind above 10,000 feet through alpine blizzards.",
            "Leaps effortlessly across terrifying cliff ledges to lick mineral salt seams.",
        ],
    ),
    "Snowshoe Hare": (
        "Crepuscular",
        [
            "Huge splayed furry hind feet spread weight cleanly atop deep winter snow.",
            "Seasonal molts turn coats snow-white each autumn, leaving only black ear tips.",
            "Ten-year population surges directly drive northern Canada lynx boom cycles.",
        ],
    ),
    "Mallard": (
        "Diurnal",
        [
            "Males gleam in iridescent emerald green heads, while hens wear mottled camouflage.",
            "Dabbling feeders tip tails skyward to strain submerged seeds and water insects.",
            "Wild and feral mallards form the ancestral lineage behind most domestic ducks.",
        ],
    ),
}


def _format_hotspot(park: dict) -> str:
    name = park["name"]
    if name.endswith(" NP"):
        name = f"{name[:-3]} National Park"
    state = park.get("state") or park.get("country") or "US"
    return f"{name}, {state}"


def _pick_empirical_hotspots(taxon_id: int | None) -> list[str]:
    if not taxon_id or not GEO_ATLAS.ready:
        return []
    res = GEO_ATLAS.get_parks_for_species(taxon_id, month=None)
    parks = res.get("results", [])
    if not parks:
        return []

    def type_rank(p: dict) -> int:
        pt = str(p.get("type", "")).lower()
        for idx, pref in enumerate(PREFERRED_PARK_TYPES):
            if pref in pt:
                return idx
        return len(PREFERRED_PARK_TYPES)

    # Prefer flagship park types from distinct states/regions
    ordered = sorted(
        parks[:80],
        key=lambda p: (type_rank(p), -p.get("observationCount", 0)),
    )
    chosen: list[str] = []
    seen_states: set[str] = set()
    for p in ordered:
        st = p.get("state", "")
        label = _format_hotspot(p)
        if st not in seen_states and label not in chosen:
            chosen.append(label)
            if st:
                seen_states.add(st)
        if len(chosen) == 3:
            break

    if len(chosen) < 3:
        for p in ordered:
            label = _format_hotspot(p)
            if label not in chosen:
                chosen.append(label)
            if len(chosen) == 3:
                break

    return chosen


CURATED_TIERS: dict[str, str] = {
    # Abundant (27)
    "White-tailed Deer": "Abundant",
    "Raccoon": "Abundant",
    "Virginia Opossum": "Abundant",
    "Eastern Gray Squirrel": "Abundant",
    "Eastern Fox Squirrel": "Abundant",
    "American Red Squirrel": "Abundant",
    "Eastern Chipmunk": "Abundant",
    "Groundhog": "Abundant",
    "Eastern Cottontail": "Abundant",
    "Domestic Cat": "Abundant",
    "Domestic Dog": "Abundant",
    "Canada Goose": "Abundant",
    "Mallard": "Abundant",
    "Northern Cardinal": "Abundant",
    "Blue Jay": "Abundant",
    "Red-tailed Hawk": "Abundant",
    "Great Blue Heron": "Abundant",
    "Wild Turkey": "Abundant",
    "European Starling": "Abundant",
    "House Sparrow": "Abundant",
    "Rock Pigeon": "Abundant",
    "American Bullfrog": "Abundant",
    "Eastern Newt": "Abundant",
    "Common Garter Snake": "Abundant",
    "Painted Turtle": "Abundant",
    "Common Snapping Turtle": "Abundant",
    "Brown Anole": "Abundant",
    # Sporadic (27)
    "American Black Bear": "Sporadic",
    "American Bison": "Sporadic",
    "Elk": "Sporadic",
    "Pronghorn": "Sporadic",
    "Coyote": "Sporadic",
    "Red Fox": "Sporadic",
    "Striped Skunk": "Sporadic",
    "North American Beaver": "Sporadic",
    "Nine-banded Armadillo": "Sporadic",
    "Yellow-bellied Marmot": "Sporadic",
    "Black-tailed Prairie Dog": "Sporadic",
    "Wild Boar": "Sporadic",
    "Nutria": "Sporadic",
    "Bald Eagle": "Sporadic",
    "Osprey": "Sporadic",
    "Great Horned Owl": "Sporadic",
    "Peregrine Falcon": "Sporadic",
    "Brown Pelican": "Sporadic",
    "Mute Swan": "Sporadic",
    "Ring-necked Pheasant": "Sporadic",
    "Harbor Seal": "Sporadic",
    "California Sea Lion": "Sporadic",
    "American Alligator": "Sporadic",
    "Common Box Turtle": "Sporadic",
    "Green Anole": "Sporadic",
    "Green Iguana": "Sporadic",
    "Cane Toad": "Sporadic",
    # Elusive (18)
    "Grizzly Bear": "Elusive",
    "Moose": "Elusive",
    "Bobcat": "Elusive",
    "Gray Wolf": "Elusive",
    "Bighorn Sheep": "Elusive",
    "Mountain Goat": "Elusive",
    "Caribou": "Elusive",
    "Gray Fox": "Elusive",
    "American Badger": "Elusive",
    "American Mink": "Elusive",
    "North American River Otter": "Elusive",
    "North American Porcupine": "Elusive",
    "Snowshoe Hare": "Elusive",
    "Snowy Owl": "Elusive",
    "Barn Owl": "Elusive",
    "Spotted Salamander": "Elusive",
    "Western Diamondback Rattlesnake": "Elusive",
    "Eastern Copperhead": "Elusive",
    # Scarce (11)
    "Mountain Lion": "Scarce",
    "Walrus": "Scarce",
    "Arctic Fox": "Scarce",
    "Thinhorn Sheep": "Scarce",
    "Muskox": "Scarce",
    "American Marten": "Scarce",
    "Sea Otter": "Scarce",
    "Northern Elephant Seal": "Scarce",
    "American Crocodile": "Scarce",
    "Gila Monster": "Scarce",
    "Desert Tortoise": "Scarce",
    # Wonder (7)
    "Polar Bear": "Wonder",
    "Wolverine": "Wonder",
    "Jaguar": "Wonder",
    "Ocelot": "Wonder",
    "Black-footed Ferret": "Wonder",
    "Whooping Crane": "Wonder",
    "Eastern Hellbender": "Wonder",
    # Anomaly (10)
    "Gemsbok": "Anomaly",
    "Rhesus Macaque": "Anomaly",
    "Burmese Python": "Anomaly",
    "Nile Monitor": "Anomaly",
    "Argentine Black and White Tegu": "Anomaly",
    "Veiled Chameleon": "Anomaly",
    "Tokay Gecko": "Anomaly",
    "Axis Deer": "Anomaly",
    "Monk Parakeet": "Anomaly",
    "American Flamingo": "Anomaly",
}

ZONE_AND_SCALE: dict[str, tuple[str, float, str]] = {
    "American Bison": ("Tallgrass", 6.0, "~6 ft tall"),
    "American Black Bear": ("Forest Floor", 5.2, "~5.2 ft tall"),
    "Grizzly Bear": ("Alpine Rock", 7.0, "~7 ft tall"),
    "Moose": ("Wetland Marsh", 6.5, "~6.5 ft shoulder"),
    "White-tailed Deer": ("Forest Floor", 3.4, "~3.4 ft tall"),
    "Mountain Lion": ("Alpine Rock", 2.8, "~7.5 ft long"),
    "Coyote": ("Tallgrass", 2.0, "~2 ft tall"),
    "Bobcat": ("Understory", 1.8, "~22 in tall"),
    "Gray Wolf": ("Forest Floor", 2.7, "~2.7 ft tall"),
    "Raccoon": ("Backyard", 1.2, "~14 in tall"),
    "North American Beaver": ("Water's Edge", 1.5, "~3.5 ft long"),
    "Striped Skunk": ("Backyard", 0.9, "~11 in tall"),
    "Virginia Opossum": ("Backyard", 0.9, "~2.5 ft long"),
    "Eastern Gray Squirrel": ("Canopy", 0.85, "~18 in w/ tail"),
    "Red Fox": ("Tallgrass", 1.5, "~18 in tall"),
    "Bald Eagle": ("Open Sky", 3.2, "~6.5 ft span"),
    "Red-tailed Hawk": ("Open Sky", 2.0, "~4 ft span"),
    "Great Blue Heron": ("Water's Edge", 4.0, "~4 ft tall"),
    "Wild Turkey": ("Forest Floor", 3.2, "~3.2 ft tall"),
    "Canada Goose": ("Water's Edge", 2.6, "~5 ft span"),
    "American Alligator": ("Wetland Marsh", 1.6, "~11 ft long"),
    "Common Box Turtle": ("Forest Floor", 0.5, "~6 in shell"),
    "American Crocodile": ("Coastal Surf", 1.8, "~12 ft long"),
    "Burmese Python": ("Wetland Marsh", 1.1, "~14 ft long"),
    "Green Iguana": ("Canopy", 1.4, "~5 ft w/ tail"),
    "Argentine Black and White Tegu": ("Understory", 0.9, "~4 ft long"),
    "Cane Toad": ("Backyard", 0.55, "~6 in long"),
    "European Starling": ("Backyard", 0.7, "~8.5 in tall"),
    "House Sparrow": ("Backyard", 0.55, "~6.5 in tall"),
    "Rock Pigeon": ("Backyard", 1.0, "~13 in tall"),
    "Monk Parakeet": ("Canopy", 0.95, "~11 in tall"),
    "Wild Boar": ("Forest Floor", 2.8, "~3 ft tall"),
    "Nutria": ("Wetland Marsh", 1.1, "~2.5 ft long"),
    "Elk": ("Tallgrass", 5.0, "~5 ft shoulder"),
    "Pronghorn": ("Tallgrass", 3.1, "~3.1 ft tall"),
    "Northern Cardinal": ("Understory", 0.75, "~9 in tall"),
    "American Bullfrog": ("Water's Edge", 0.65, "~7 in body"),
    "Gila Monster": ("Desert Floor", 0.55, "~20 in long"),
    "Nine-banded Armadillo": ("Burrows", 0.85, "~2.5 ft long"),
    "Bighorn Sheep": ("Alpine Rock", 3.3, "~3.3 ft tall"),
    "North American River Otter": ("Water's Edge", 1.2, "~3.8 ft long"),
    "Polar Bear": ("Pack Ice", 8.5, "~8.5 ft reared"),
    "Arctic Fox": ("Tundra Flats", 1.1, "~12 in tall"),
    "Caribou": ("Tundra Flats", 4.2, "~4.2 ft tall"),
    "Thinhorn Sheep": ("Alpine Rock", 3.2, "~3.2 ft tall"),
    "Muskox": ("Tundra Flats", 4.8, "~4.8 ft tall"),
    "Wolverine": ("Alpine Rock", 1.6, "~3.2 ft long"),
    "Spotted Salamander": ("Forest Floor", 0.55, "~7.5 in long"),
    "Eastern Newt": ("Wetland Marsh", 0.35, "~4 in long"),
    "Eastern Hellbender": ("Water's Edge", 0.65, "~20 in long"),
    "Snowy Owl": ("Tundra Flats", 2.1, "~5 ft span"),
    "Peregrine Falcon": ("Open Sky", 1.5, "~3.5 ft span"),
    "Barn Owl": ("Open Sky", 1.3, "~3.5 ft span"),
    "Ring-necked Pheasant": ("Tallgrass", 1.4, "~2.5 ft w/ tail"),
    "Mute Swan": ("Water's Edge", 3.4, "~7 ft span"),
    "Brown Anole": ("Understory", 0.45, "~7 in w/ tail"),
    "Nile Monitor": ("Water's Edge", 1.2, "~5.5 ft long"),
    "Axis Deer": ("Tallgrass", 3.0, "~3 ft tall"),
    "Blue Jay": ("Canopy", 0.95, "~11 in tall"),
    "Harbor Seal": ("Coastal Surf", 1.6, "~5.5 ft long"),
    "California Sea Lion": ("Coastal Surf", 2.8, "~7 ft long"),
    "Walrus": ("Pack Ice", 3.8, "~10 ft long"),
    "Northern Elephant Seal": ("Coastal Surf", 4.0, "~14 ft long"),
    "Great Horned Owl": ("Canopy", 1.9, "~4.5 ft span"),
    "Veiled Chameleon": ("Canopy", 0.9, "~18 in long"),
    "Tokay Gecko": ("Understory", 0.6, "~12 in long"),
    "Eastern Chipmunk": ("Burrows", 0.55, "~10 in w/ tail"),
    "Osprey": ("Water's Edge", 2.0, "~5.5 ft span"),
    "Brown Pelican": ("Coastal Surf", 3.8, "~6.8 ft span"),
    "Western Diamondback Rattlesnake": ("Desert Floor", 0.85, "~5 ft long"),
    "Common Garter Snake": ("Backyard", 0.55, "~2.5 ft long"),
    "Eastern Copperhead": ("Forest Floor", 0.65, "~3 ft long"),
    "Domestic Cat": ("Backyard", 0.9, "~10 in tall"),
    "Domestic Dog": ("Backyard", 2.1, "~2.1 ft tall"),
    "Common Snapping Turtle": ("Wetland Marsh", 0.8, "~15 in shell"),
    "Painted Turtle": ("Water's Edge", 0.5, "~6 in shell"),
    "Eastern Cottontail": ("Backyard", 0.85, "~15 in long"),
    "American Mink": ("Water's Edge", 0.7, "~2 ft long"),
    "Black-tailed Prairie Dog": ("Burrows", 1.1, "~15 in tall"),
    "North American Porcupine": ("Canopy", 1.3, "~2.8 ft long"),
    "Jaguar": ("Understory", 2.5, "~6 ft long"),
    "Eastern Fox Squirrel": ("Canopy", 0.95, "~22 in w/ tail"),
    "American Red Squirrel": ("Canopy", 0.75, "~13 in w/ tail"),
    "Groundhog": ("Burrows", 1.1, "~24 in long"),
    "Yellow-bellied Marmot": ("Alpine Rock", 1.1, "~22 in long"),
    "Desert Tortoise": ("Desert Floor", 0.65, "~13 in shell"),
    "Rhesus Macaque": ("Canopy", 1.8, "~21 in tall"),
    "American Badger": ("Burrows", 1.0, "~28 in long"),
    "American Marten": ("Canopy", 0.85, "~2 ft long"),
    "Ocelot": ("Understory", 1.6, "~3.3 ft long"),
    "Gemsbok": ("Desert Floor", 4.0, "~4 ft shoulder"),
    "Gray Fox": ("Understory", 1.3, "~16 in tall"),
    "Black-footed Ferret": ("Burrows", 0.65, "~20 in long"),
    "Sea Otter": ("Coastal Surf", 1.2, "~4 ft long"),
    "American Flamingo": ("Coastal Surf", 4.5, "~4.5 ft tall"),
    "Green Anole": ("Canopy", 0.45, "~7 in w/ tail"),
    "Whooping Crane": ("Wetland Marsh", 5.0, "~5 ft tall"),
    "Mountain Goat": ("Alpine Rock", 3.5, "~3.5 ft tall"),
    "Snowshoe Hare": ("Understory", 1.0, "~18 in long"),
    "Mallard": ("Water's Edge", 1.3, "~22 in long"),
}

SIL_DIR = ROOT / "frontend" / "public" / "icons" / "sil"

# (diet, weight_label, social, scale_axis, visual_scale_ft, scale_label, scale_ref)
SPECIES_DETAILS: dict[str, tuple[str, str, str, str, float, str, str]] = {
    "American Bison": ("Herbivore", "1,000–2,000 lb", "Herd", "height", 6.0, "~6 ft tall", "person"),
    "American Black Bear": ("Omnivore", "150–400 lb", "Solitary", "height", 5.2, "~5.2 ft standing", "person"),
    "Grizzly Bear": ("Omnivore", "400–850 lb", "Solitary", "height", 4.4, "~4.4 ft shoulder", "person"),
    "Moose": ("Herbivore", "800–1,500 lb", "Solitary", "height", 6.5, "~6.5 ft shoulder", "person"),
    "White-tailed Deer": ("Herbivore", "100–300 lb", "Herd", "height", 3.5, "~3.5 ft shoulder", "person"),
    "Mountain Lion": ("Carnivore", "110–180 lb", "Solitary", "length", 7.2, "~7.2 ft w/ tail", "person"),
    "Coyote": ("Omnivore", "20–45 lb", "Pack", "length", 3.8, "~3.8 ft long", "park_bench"),
    "Bobcat": ("Carnivore", "15–35 lb", "Solitary", "length", 3.0, "~3 ft long", "park_bench"),
    "Gray Wolf": ("Carnivore", "70–130 lb", "Pack", "length", 5.2, "~5.2 ft long", "person"),
    "Raccoon": ("Omnivore", "10–26 lb", "Family Group", "length", 2.4, "~28 in w/ tail", "cereal_box"),
    "North American Beaver": ("Herbivore", "35–65 lb", "Family Group", "length", 3.5, "~3.5 ft w/ tail", "park_bench"),
    "Striped Skunk": ("Omnivore", "4–12 lb", "Solitary", "length", 2.1, "~25 in w/ tail", "cereal_box"),
    "Virginia Opossum": ("Omnivore", "4–14 lb", "Solitary", "length", 2.4, "~29 in w/ tail", "cereal_box"),
    "Eastern Gray Squirrel": ("Seed & Fruit", "1–1.5 lb", "Solitary", "length", 1.5, "~18 in w/ tail", "banana"),
    "Red Fox": ("Omnivore", "9–15 lb", "Mated Pair", "length", 3.4, "~3.4 ft w/ tail", "park_bench"),
    "Bald Eagle": ("Piscivore", "8–14 lb", "Mated Pair", "height", 3.0, "~3 ft tall (6.5 ft span)", "person"),
    "Red-tailed Hawk": ("Carnivore", "2–3.5 lb", "Mated Pair", "height", 1.8, "~22 in tall (4 ft span)", "cereal_box"),
    "Great Blue Heron": ("Piscivore", "4–6 lb", "Solitary", "height", 4.0, "~4 ft tall", "person"),
    "Wild Turkey": ("Omnivore", "11–24 lb", "Flock", "height", 3.2, "~3.2 ft tall", "person"),
    "Canada Goose": ("Herbivore", "7–14 lb", "Flock", "height", 2.8, "~2.8 ft tall", "person"),
    "American Alligator": ("Carnivore", "400–1,000 lb", "Solitary", "length", 11.0, "~11 ft long", "sedan"),
    "Common Box Turtle": ("Omnivore", "0.8–1.5 lb", "Solitary", "length", 0.55, "~6.5 in shell", "apple"),
    "American Crocodile": ("Carnivore", "500–1,200 lb", "Solitary", "length", 12.0, "~12 ft long", "sedan"),
    "Burmese Python": ("Carnivore", "80–200 lb", "Solitary", "length", 5.0, "~14 ft long (coiled)", "sedan"),
    "Green Iguana": ("Herbivore", "8–17 lb", "Colony", "length", 4.8, "~5 ft w/ tail", "park_bench"),
    "Argentine Black and White Tegu": ("Omnivore", "6–15 lb", "Solitary", "length", 4.0, "~4 ft w/ tail", "park_bench"),
    "Cane Toad": ("Insectivore", "1–3 lb", "Solitary", "length", 0.55, "~6.5 in body", "apple"),
    "European Starling": ("Omnivore", "2.5–3.5 oz", "Flock", "height", 0.7, "~8.5 in tall", "soda_can"),
    "House Sparrow": ("Seed & Fruit", "0.9–1.2 oz", "Flock", "height", 0.54, "~6.5 in tall", "apple"),
    "Rock Pigeon": ("Seed & Fruit", "9–13 oz", "Flock", "height", 1.0, "~12 in tall", "cereal_box"),
    "Monk Parakeet": ("Seed & Fruit", "3.5–4.5 oz", "Colony", "height", 0.9, "~11 in tall", "banana"),
    "Wild Boar": ("Omnivore", "110–250 lb", "Herd", "length", 4.6, "~4.6 ft long", "park_bench"),
    "Nutria": ("Herbivore", "12–20 lb", "Colony", "length", 2.8, "~2.8 ft w/ tail", "park_bench"),
    "Elk": ("Herbivore", "500–750 lb", "Herd", "height", 5.0, "~5 ft shoulder", "person"),
    "Pronghorn": ("Herbivore", "90–140 lb", "Herd", "height", 3.1, "~3.1 ft shoulder", "person"),
    "Northern Cardinal": ("Seed & Fruit", "1.5–1.8 oz", "Mated Pair", "height", 0.72, "~8.5 in tall", "soda_can"),
    "American Bullfrog": ("Carnivore", "0.5–1.5 lb", "Solitary", "length", 0.6, "~7 in body", "soda_can"),
    "Gila Monster": ("Carnivore", "1–2.5 lb", "Solitary", "length", 1.6, "~19 in long", "banana"),
    "Nine-banded Armadillo": ("Insectivore", "8–17 lb", "Solitary", "length", 2.5, "~2.5 ft w/ tail", "cereal_box"),
    "Bighorn Sheep": ("Herbivore", "140–280 lb", "Herd", "height", 3.3, "~3.3 ft shoulder", "person"),
    "North American River Otter": ("Piscivore", "11–30 lb", "Family Group", "length", 3.8, "~3.8 ft w/ tail", "park_bench"),
    "Polar Bear": ("Carnivore", "600–1,300 lb", "Solitary", "height", 5.0, "~5 ft shoulder (~9 ft reared)", "person"),
    "Arctic Fox": ("Omnivore", "7–17 lb", "Mated Pair", "length", 2.7, "~32 in w/ tail", "park_bench"),
    "Caribou": ("Herbivore", "240–500 lb", "Herd", "height", 4.2, "~4.2 ft shoulder", "person"),
    "Thinhorn Sheep": ("Herbivore", "110–200 lb", "Herd", "height", 3.2, "~3.2 ft shoulder", "person"),
    "Muskox": ("Herbivore", "500–850 lb", "Herd", "height", 4.8, "~4.8 ft shoulder", "person"),
    "Wolverine": ("Carnivore", "24–45 lb", "Solitary", "length", 3.3, "~3.3 ft long", "park_bench"),
    "Spotted Salamander": ("Insectivore", "0.7–1.2 oz", "Solitary", "length", 0.62, "~7.5 in long", "apple"),
    "Eastern Newt": ("Insectivore", "0.1–0.2 oz", "Solitary", "length", 0.35, "~4 in long", "apple"),
    "Eastern Hellbender": ("Carnivore", "1.5–4 lb", "Solitary", "length", 1.65, "~20 in long", "banana"),
    "Snowy Owl": ("Carnivore", "3.5–5.5 lb", "Solitary", "height", 2.0, "~2 ft tall (5 ft span)", "person"),
    "Peregrine Falcon": ("Carnivore", "1.3–2.5 lb", "Mated Pair", "height", 1.5, "~18 in tall", "cereal_box"),
    "Barn Owl": ("Carnivore", "0.9–1.5 lb", "Mated Pair", "height", 1.3, "~15 in tall", "cereal_box"),
    "Ring-necked Pheasant": ("Omnivore", "2–3 lb", "Flock", "length", 2.6, "~2.6 ft w/ tail", "cereal_box"),
    "Mute Swan": ("Herbivore", "20–28 lb", "Mated Pair", "length", 4.8, "~4.8 ft long (7 ft span)", "person"),
    "Brown Anole": ("Insectivore", "0.15–0.3 oz", "Territorial", "height", 0.55, "~7 in w/ tail", "apple"),
    "Nile Monitor": ("Carnivore", "10–25 lb", "Solitary", "height", 3.5, "~5.5 ft long", "park_bench"),
    "Axis Deer": ("Herbivore", "110–190 lb", "Herd", "height", 3.0, "~3 ft shoulder", "person"),
    "Blue Jay": ("Omnivore", "2.5–3.8 oz", "Flock", "height", 0.92, "~11 in tall", "banana"),
    "Harbor Seal": ("Piscivore", "130–280 lb", "Colony", "length", 5.5, "~5.5 ft long", "park_bench"),
    "California Sea Lion": ("Piscivore", "220–750 lb", "Colony", "length", 7.0, "~7 ft long", "sedan"),
    "Walrus": ("Carnivore", "1,800–3,700 lb", "Herd", "length", 10.0, "~10 ft long", "sedan"),
    "Northern Elephant Seal": ("Piscivore", "1,500–4,500 lb", "Colony", "height", 6.2, "~14 ft long (~6 ft reared)", "sedan"),
    "Great Horned Owl": ("Carnivore", "2.5–4.5 lb", "Mated Pair", "height", 1.9, "~23 in tall (4.5 ft span)", "person"),
    "Veiled Chameleon": ("Insectivore", "4–8 oz", "Solitary", "length", 1.4, "~17 in w/ tail", "banana"),
    "Tokay Gecko": ("Insectivore", "5–11 oz", "Solitary", "length", 1.0, "~12 in long", "soda_can"),
    "Eastern Chipmunk": ("Seed & Fruit", "2.5–4.5 oz", "Solitary", "length", 0.8, "~9.5 in w/ tail", "apple"),
    "Osprey": ("Piscivore", "3–4.5 lb", "Mated Pair", "height", 2.0, "~2 ft tall (5.5 ft span)", "person"),
    "Brown Pelican": ("Piscivore", "6–11 lb", "Flock", "height", 3.5, "~3.5 ft tall (6.8 ft span)", "person"),
    "Western Diamondback Rattlesnake": ("Carnivore", "3–8 lb", "Solitary", "length", 1.9, "~5 ft long (coiled)", "park_bench"),
    "Common Garter Snake": ("Carnivore", "3–6 oz", "Solitary", "length", 1.0, "~2.5 ft long (coiled)", "cereal_box"),
    "Eastern Copperhead": ("Carnivore", "10–18 oz", "Solitary", "length", 1.4, "~3 ft long (coiled)", "park_bench"),
    "Domestic Cat": ("Carnivore", "8–12 lb", "Solitary", "height", 0.9, "~10 in shoulder", "cereal_box"),
    "Domestic Dog": ("Omnivore", "20–85 lb", "Pack", "height", 2.0, "~2 ft shoulder", "park_bench"),
    "Common Snapping Turtle": ("Omnivore", "15–35 lb", "Solitary", "length", 1.5, "~15 in shell", "cereal_box"),
    "Painted Turtle": ("Omnivore", "0.5–1.2 lb", "Basking Group", "length", 0.5, "~6 in shell", "apple"),
    "Eastern Cottontail": ("Herbivore", "2–3.5 lb", "Solitary", "length", 1.3, "~15 in long", "cereal_box"),
    "American Mink": ("Carnivore", "1.5–3 lb", "Solitary", "length", 2.0, "~2 ft w/ tail", "cereal_box"),
    "Black-tailed Prairie Dog": ("Herbivore", "1.5–3 lb", "Colony", "length", 1.25, "~15 in long", "cereal_box"),
    "North American Porcupine": ("Herbivore", "12–28 lb", "Solitary", "length", 2.7, "~2.7 ft long", "park_bench"),
    "Jaguar": ("Carnivore", "125–250 lb", "Solitary", "length", 5.8, "~5.8 ft long", "person"),
    "Eastern Fox Squirrel": ("Seed & Fruit", "1.5–2.5 lb", "Solitary", "length", 1.8, "~21 in w/ tail", "banana"),
    "American Red Squirrel": ("Seed & Fruit", "7–9 oz", "Solitary", "length", 1.1, "~13 in w/ tail", "banana"),
    "Groundhog": ("Herbivore", "6–13 lb", "Solitary", "length", 2.0, "~24 in long", "cereal_box"),
    "Yellow-bellied Marmot": ("Herbivore", "5–11 lb", "Colony", "length", 1.8, "~22 in long", "cereal_box"),
    "Desert Tortoise": ("Herbivore", "8–15 lb", "Solitary", "length", 1.1, "~13 in shell", "banana"),
    "Rhesus Macaque": ("Omnivore", "12–20 lb", "Troop", "height", 1.8, "~21 in tall", "person"),
    "American Badger": ("Carnivore", "14–25 lb", "Solitary", "length", 2.4, "~28 in long", "park_bench"),
    "American Marten": ("Carnivore", "1.5–3 lb", "Solitary", "length", 2.0, "~2 ft w/ tail", "cereal_box"),
    "Ocelot": ("Carnivore", "18–35 lb", "Solitary", "length", 3.3, "~3.3 ft long", "park_bench"),
    "Gemsbok": ("Herbivore", "400–530 lb", "Herd", "height", 4.0, "~4 ft shoulder", "person"),
    "Gray Fox": ("Omnivore", "7–13 lb", "Mated Pair", "length", 3.1, "~3.1 ft w/ tail", "park_bench"),
    "Black-footed Ferret": ("Carnivore", "1.5–2.5 lb", "Solitary", "length", 1.7, "~20 in long", "banana"),
    "Sea Otter": ("Carnivore", "45–90 lb", "Raft", "length", 4.2, "~4.2 ft long", "park_bench"),
    "American Flamingo": ("Omnivore", "4.5–8 lb", "Flock", "height", 4.5, "~4.5 ft tall", "person"),
    "Green Anole": ("Insectivore", "0.1–0.2 oz", "Territorial", "height", 0.55, "~7 in w/ tail", "apple"),
    "Whooping Crane": ("Omnivore", "12–17 lb", "Mated Pair", "height", 5.0, "~5 ft tall", "person"),
    "Mountain Goat": ("Herbivore", "130–280 lb", "Herd", "height", 3.5, "~3.5 ft shoulder", "person"),
    "Snowshoe Hare": ("Herbivore", "2.5–4 lb", "Solitary", "length", 1.5, "~18 in long", "cereal_box"),
    "Mallard": ("Omnivore", "2–3 lb", "Flock", "length", 1.8, "~22 in long", "cereal_box"),
}


def _measure_silhouette_bbox(name: str) -> list[float]:
    """Return [w_frac, h_frac, bottom_pad_frac] from opaque pixels of the species silhouette."""
    slug = name.lower().replace(" ", "_")
    path = SIL_DIR / f"{slug}.webp"
    if not path.exists():
        return [0.7, 0.7, 0.15]
    im = Image.open(path).convert("RGBA")
    w, h = im.size
    mask = im.split()[3].point(lambda a: 255 if a > 12 else 0)
    bbox = mask.getbbox()
    if not bbox:
        return [0.7, 0.7, 0.15]
    x0, y0, x1, y1 = bbox
    return [
        round((x1 - x0) / w, 4),
        round((y1 - y0) / h, 4),
        round((h - y1) / h, 4),
    ]


def _compute_tile_scale(scale_ft: float) -> float:
    """Smooth log-scale sizing factor (0.56..0.86) for AniDex grid portraits."""
    clamped = max(0.35, min(14.0, scale_ft))
    t = math.log10(clamped / 0.35) / math.log10(14.0 / 0.35)
    return round(0.56 + t * 0.30, 3)


def _compute_empirical_stats(sp: dict) -> tuple[str, str]:
    """Return curated 5+1 Encounter Tier and empirical Peak Season from GeoAtlas grid."""
    name = sp["name"]
    tid = sp.get("taxonomy", {}).get("taxon_id")
    gidx = GEO_ATLAS.taxon_to_grid_idx.get(int(tid)) if tid else None
    sp_cells = GEO_ATLAS.species_cells.get(gidx, {}) if gidx is not None else {}

    total_vec = np.zeros(12, dtype=np.float32)
    for v in sp_cells.values():
        total_vec += v
    peak_season = _format_peak_months(total_vec) if sp_cells else "Year-Round"
    tier = CURATED_TIERS[name]
    return tier, peak_season


def main() -> None:
    cfg = json.loads(API_CFG_PATH.read_text(encoding="utf-8"))
    cfg_names = {s["name"] for s in cfg}
    missing = cfg_names - set(BIOME_TABLE.keys())
    extra = set(BIOME_TABLE.keys()) - cfg_names
    if missing or extra:
        raise RuntimeError(f"BIOME_TABLE mismatch: missing={missing}, extra={extra}")

    missing_facts = cfg_names - set(FIELD_FACTS.keys())
    extra_facts = set(FIELD_FACTS.keys()) - cfg_names
    if missing_facts or extra_facts:
        raise RuntimeError(f"FIELD_FACTS mismatch: missing={missing_facts}, extra={extra_facts}")

    missing_tiers = cfg_names - set(CURATED_TIERS.keys())
    extra_tiers = set(CURATED_TIERS.keys()) - cfg_names
    if missing_tiers or extra_tiers:
        raise RuntimeError(f"CURATED_TIERS mismatch: missing={missing_tiers}, extra={extra_tiers}")

    missing_zones = cfg_names - set(ZONE_AND_SCALE.keys())
    extra_zones = set(ZONE_AND_SCALE.keys()) - cfg_names
    if missing_zones or extra_zones:
        raise RuntimeError(f"ZONE_AND_SCALE mismatch: missing={missing_zones}, extra={extra_zones}")

    missing_details = cfg_names - set(SPECIES_DETAILS.keys())
    extra_details = set(SPECIES_DETAILS.keys()) - cfg_names
    if missing_details or extra_details:
        raise RuntimeError(f"SPECIES_DETAILS mismatch: missing={missing_details}, extra={extra_details}")

    replaced_count = 0
    for sp in cfg:
        name = sp["name"]
        primary, multi = BIOME_TABLE[name]
        sp["ecosystem"] = primary
        sp["ecosystems"] = list(multi)

        tier, peak_season = _compute_empirical_stats(sp)
        activity_window, facts = FIELD_FACTS[name]
        zone, _, _ = ZONE_AND_SCALE[name]
        diet, weight_label, social, scale_axis, scale_ft, scale_label, scale_ref = SPECIES_DETAILS[name]
        sp["encounter_tier"] = tier
        sp["peak_season"] = peak_season
        sp["activity_window"] = activity_window
        sp["zone"] = zone
        sp["diet"] = diet
        sp["weight_label"] = weight_label
        sp["social"] = social
        sp["scale_axis"] = scale_axis
        sp["scale_ft"] = scale_ft
        sp["scale_label"] = scale_label
        sp["scale_ref"] = scale_ref
        sp["sil_bbox"] = _measure_silhouette_bbox(name)
        sp["tile_scale"] = _compute_tile_scale(scale_ft)
        sp["fun_facts"] = list(facts)

        if name in EXPLICIT_HOTSPOTS:
            sp["hotspots"] = list(EXPLICIT_HOTSPOTS[name])
            replaced_count += 1
            continue

        cur_hs = sp.get("hotspots") or []
        needs_replace = not cur_hs or any(
            frag in h.lower() for h in cur_hs for frag in PLACEHOLDER_FRAGMENTS
        )
        if needs_replace:
            tid = sp.get("taxonomy", {}).get("taxon_id")
            empirical = _pick_empirical_hotspots(tid)
            if empirical:
                sp["hotspots"] = empirical
                replaced_count += 1

    payload = json.dumps(cfg, indent=4, ensure_ascii=False) + "\n"
    API_CFG_PATH.write_text(payload, encoding="utf-8")
    WEB_CFG_PATH.write_text(payload, encoding="utf-8")
    print(f"Curated {len(cfg)} species ({replaced_count} hotspot lists updated) and synced both JSON configs.")


if __name__ == "__main__":
    main()
