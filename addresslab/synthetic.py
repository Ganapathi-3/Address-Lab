"""Reproducible fictional addresses. Each split owns its wording and place names."""
import random

LABELS = ("flat", "houseorplot", "landparcel", "commercial unit", "others")
SEED = 1729

# Place names are shared by all five classes. A locality shouldn't encode a class.
TRAIN_PLACES = ("Aster", "Beech", "Brook", "Canary", "Clover", "Copper", "Elm",
                "Finch", "Heron", "Indigo", "Iris", "Juniper", "Linden", "Orchid",
                "Pearl", "Reed", "Silver", "Spruce", "Stone", "Walnut")
TEST_PLACES = ("Amber", "Birch", "Dahlia", "Foxglove", "Laurel", "Moss", "Quartz", "Saffron")

TRAIN = {
    "flat": (
        "Flat {b}-{n}, {project} Heights, Floor {f}",
        "Apt {n} in Tower {b}, {project} Court",
        "Apartment No {n}, {project} Residency",
        "Unit {n}, {project} Apartments, Block {b}",
        "Floor {f}, Flat {n}, {project} Towers",
        "Penthouse {b}, Tower {f}, {project} Gardens",
        "{project} Flats, Wing {b}, Door {n}",
        "{project} Society, {f}th floor, Apt {n}",
        "Studio apartment {n}, {project} Square",
        "Block {b}, Unit {n}, {project} Heights",
    ),
    "houseorplot": (
        "House No. {n}, {project} Enclave",
        "Residential plot {b}/{n}, {project} Layout",
        "Villa {n}, {project} Colony",
        "Door No {n}, Independent House, {project} Lane",
        "{project} Extension, Plot No {n}, Sector {f}",
        "Row house {b}-{n}, {project} Gardens",
        "Bungalow {n} near {project} Market",
        "Site {n}, Residential Layout, {project} Road",
        "H No {n}/{f}, {project} Nagar",
        "Duplex {b}, {project} Villas",
    ),
    "landparcel": (
        "Survey No {n}/{f}, {project} Village",
        "Agricultural land, Khasra {n}, {project}",
        "Farmland {n}, {project} Taluk",
        "Gat No {n}, {project} Village, {f} acres",
        "Khasra No {n}, {project}, near Panchayat Office",
        "Vacant land, Patta {n}/{f}, {project} fields",
        "Sy No {n}, {project} Gram, {f} hectares",
        "Revenue parcel {n}, {project} Tehsil",
        "Farm land {n}, {project} Ward",
        "Khata {n}, {project} Village",
    ),
    "commercial unit": (
        "Shop No {n}, {project} Plaza, Ground Floor",
        "Office {b}-{n}, {project} Business Park",
        "Retail unit {n}, {project} Market",
        "Showroom {n}, {project} Arcade",
        "Warehouse {n}, {project} Industrial Estate",
        "{project} Mall, Shop {n}, Level {f}",
        "Commercial Unit {n}, {project} Towers",
        "Godown {n}, {project} Trade Centre",
        "{project} Complex, Office No {n}, Floor {f}",
        "Unit {b}-{n}, {project} Business Centre",
    ),
    "others": (
        "Near {project} Bus Stand",
        "Opposite {project} School, Ward {f}",
        "{project} Crossing, behind the water tank",
        "Landmark only, {project} Bridge",
        "Ward {f}, {project} East",
        "{project} Main Road",
        "Near {project} Post Office",
        "Beside {project} Park, Junction {n}",
        "{project} North, Sector {f}",
        "Unit {n}, {project} Road",
    ),
}

# Fixed before fitting. No training template or local name is reused here.
TEST = {
    "flat": (
        "{project} House, Apartment {n} on floor {f}",
        "Wing {b} Flat {n}, {project} West",
        "{project} Tower {f}, apt. {b}{n}",
        "{project} Gardens, Unit {n}, floor {f}",
        "Studio {n}, {project} Court",
    ),
    "houseorplot": (
        "{project} Terrace, villa {b} no. {n}",
        "Plot {n} opposite {project} Plaza",
        "{project} Village Road, House {b}/{n}",
        "No {n}, {project} residential site",
        "Door {n}, {project} Colony",
    ),
    "landparcel": (
        "Land at {project}, survey {n}-{b}",
        "{project} West, Khasra {n}, plot {f}",
        "{project} Village, patta no {n}",
        "{f} acres of agricultural land at {project}",
        "{project} Farms, Sy. {n}/{f}",
    ),
    "commercial unit": (
        "{project} Junction, retail shop {b}{n}",
        "Suite {n}, {project} office tower",
        "{project} Road, Warehouse Unit {n}",
        "No {n}, business premises, {project} Arcade",
        "Ground floor store at {project} Square",
    ),
    "others": (
        "{project} Road, next to the bus stand",
        "{project} West, beside school gate {n}",
        "Corner of {project} Park and Lane {f}",
        "Opposite the {project} office complex",
        "{project} Extension, Ward {f}",
    ),
}


def add_noise(text, rng):
    if rng.random() < 0.4:
        text = text.replace(", ", rng.choice([" / ", "  ", ",", "\n"]))
    if rng.random() < 0.3:
        text = text.replace(" ", "\u00a0").upper()
    if rng.random() < 0.3:
        pos = rng.randrange(1, len(text))
        text = text[:pos] + rng.choice(["\u200b", "\u200d", " "]) + text[pos:]
    if rng.random() < 0.25:
        text = "".join(chr(ord(c) + 65248) if c.isdigit() else c for c in text)
    return text


def generate(split):
    """Generate balanced examples without loading files or contacting a service."""
    if split == "train":
        patterns, places, per_label = TRAIN, TRAIN_PLACES, 500
    elif split == "test":
        patterns, places, per_label = TEST, TEST_PLACES, 100
    else:
        raise ValueError("Choose train or test")

    rng = random.Random(f"{SEED}/{split}")
    rows = []
    for label in LABELS:
        choices = patterns[label]
        for i in range(per_label):
            project, neighbourhood = rng.sample(places, 2)
            line = choices[i % len(choices)].format(
                n=rng.randint(1, 950), b=rng.choice("ABCDEF"),
                f=rng.randint(4, 9), project=project
            )
            suffix = rng.choice(["Vale", "Grove", "Hill", "Bay", "Bend"])
            rows.append((add_noise(f"{line}, {neighbourhood} {suffix}", rng), label))
    rng.shuffle(rows)
    return rows
