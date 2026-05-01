"""
Data generator for Bird Migration Dashboard.
Produces 5 000+ synthetic observations across the US Pacific Flyway.
"""

import numpy as np
import pandas as pd

# ── Pacific Flyway waypoints ──────────────────────────────────────────────────
LOCATIONS = [
    {"name": "Klamath Basin, OR",          "lat": 42.05, "lon": -121.78, "region": "Oregon"},
    {"name": "Sacramento Valley, CA",       "lat": 38.58, "lon": -121.49, "region": "California"},
    {"name": "San Francisco Bay, CA",       "lat": 37.63, "lon": -122.40, "region": "California"},
    {"name": "Salton Sea, CA",              "lat": 33.30, "lon": -115.83, "region": "California"},
    {"name": "Malheur NWR, OR",             "lat": 42.82, "lon": -118.91, "region": "Oregon"},
    {"name": "Skagit Valley, WA",           "lat": 48.42, "lon": -122.34, "region": "Washington"},
    {"name": "Columbia River Delta, WA",    "lat": 46.24, "lon": -123.98, "region": "Washington"},
    {"name": "Tule Lake, CA",               "lat": 41.90, "lon": -121.47, "region": "California"},
    {"name": "Point Reyes, CA",             "lat": 38.07, "lon": -122.87, "region": "California"},
    {"name": "Puget Sound, WA",             "lat": 47.60, "lon": -122.33, "region": "Washington"},
    {"name": "Great Salt Lake, UT",         "lat": 41.18, "lon": -112.54, "region": "Utah"},
    {"name": "Bear River NWR, UT",          "lat": 41.47, "lon": -112.20, "region": "Utah"},
    {"name": "Mono Lake, CA",               "lat": 37.98, "lon": -119.12, "region": "California"},
    {"name": "Lower Klamath NWR, CA",       "lat": 41.93, "lon": -121.68, "region": "California"},
    {"name": "Upper Klamath, OR",           "lat": 42.38, "lon": -121.93, "region": "Oregon"},
    {"name": "Willapa Bay, WA",             "lat": 46.65, "lon": -123.96, "region": "Washington"},
    {"name": "Dungeness NWR, WA",           "lat": 48.15, "lon": -123.19, "region": "Washington"},
    {"name": "Humboldt Bay, CA",            "lat": 40.75, "lon": -124.23, "region": "California"},
    {"name": "Guadalupe-Nipomo Dunes, CA",  "lat": 35.01, "lon": -120.63, "region": "California"},
    {"name": "Tijuana Estuary, CA",         "lat": 32.57, "lon": -117.13, "region": "California"},
]

SPECIES = [
    "Sandhill Crane",
    "Snow Goose",
    "Canada Goose",
    "Tundra Swan",
    "Greater White-fronted Goose",
    "Mallard",
    "Northern Pintail",
    "American Avocet",
    "Dunlin",
    "Western Sandpiper",
    "Long-billed Dowitcher",
    "Black-bellied Plover",
    "Whimbrel",
    "Marbled Godwit",
    "Red Knot",
    "Peregrine Falcon",
    "Bald Eagle",
    "Osprey",
    "American White Pelican",
    "Double-crested Cormorant",
]

WEATHER_CONDITIONS = ["Clear", "Partly Cloudy", "Overcast", "Light Rain", "Foggy", "Windy"]

SEASONS = {1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring",
           5: "Spring", 6: "Summer", 7: "Summer", 8: "Summer",
           9: "Fall", 10: "Fall", 11: "Fall", 12: "Winter"}

# Species-specific habitat preferences drive which locations appear most
_SPECIES_REGION_BIAS = {
    "Sandhill Crane":              ["Oregon", "California", "Utah"],
    "Snow Goose":                  ["California", "Washington"],
    "Canada Goose":                ["Washington", "Oregon", "California"],
    "Tundra Swan":                 ["Utah", "California"],
    "Greater White-fronted Goose": ["California", "Oregon"],
    "Mallard":                     ["Washington", "Oregon", "California", "Utah"],
    "Northern Pintail":            ["California", "Washington"],
    "American Avocet":             ["Utah", "California"],
    "Dunlin":                      ["Washington", "California"],
    "Western Sandpiper":           ["Washington", "Oregon", "California"],
    "Long-billed Dowitcher":       ["California", "Washington"],
    "Black-bellied Plover":        ["California"],
    "Whimbrel":                    ["California", "Washington"],
    "Marbled Godwit":              ["California"],
    "Red Knot":                    ["California", "Washington"],
    "Peregrine Falcon":            ["California", "Oregon", "Washington"],
    "Bald Eagle":                  ["Oregon", "Washington"],
    "Osprey":                      ["Washington", "Oregon"],
    "American White Pelican":      ["Utah", "California"],
    "Double-crested Cormorant":    ["California", "Washington"],
}

# Peak migration months per species
_SPECIES_PEAK_MONTHS = {
    "Sandhill Crane":              [3, 4, 10, 11],
    "Snow Goose":                  [11, 12, 1, 2],
    "Canada Goose":                [3, 4, 9, 10],
    "Tundra Swan":                 [10, 11, 2, 3],
    "Greater White-fronted Goose": [10, 11, 3, 4],
    "Mallard":                     [9, 10, 11, 3],
    "Northern Pintail":            [8, 9, 10, 3],
    "American Avocet":             [4, 5, 8, 9],
    "Dunlin":                      [9, 10, 4, 5],
    "Western Sandpiper":           [4, 5, 7, 8],
    "Long-billed Dowitcher":       [4, 5, 8, 9],
    "Black-bellied Plover":        [5, 8, 9],
    "Whimbrel":                    [4, 5, 8],
    "Marbled Godwit":              [7, 8, 9],
    "Red Knot":                    [5, 8],
    "Peregrine Falcon":            [9, 10, 4, 5],
    "Bald Eagle":                  [11, 12, 1, 2],
    "Osprey":                      [4, 5, 9, 10],
    "American White Pelican":      [4, 5, 9, 10],
    "Double-crested Cormorant":    [3, 4, 9, 10],
}


def _wind_speed(weather: str) -> float:
    mapping = {
        "Clear": np.random.uniform(0, 10),
        "Partly Cloudy": np.random.uniform(5, 15),
        "Overcast": np.random.uniform(8, 20),
        "Light Rain": np.random.uniform(10, 25),
        "Foggy": np.random.uniform(0, 8),
        "Windy": np.random.uniform(20, 45),
    }
    return round(mapping[weather], 1)


def _migration_count(species: str, month: int, weather: str, lat: float) -> int:
    """Heuristic count: peaks during prime migration months and mild weather."""
    base = 50
    if month in _SPECIES_PEAK_MONTHS.get(species, []):
        base = np.random.randint(200, 2500)
    else:
        base = np.random.randint(5, 200)

    # Adverse weather reduces visible count
    if weather in ("Light Rain", "Foggy"):
        base = int(base * np.random.uniform(0.5, 0.8))
    if weather == "Windy":
        base = int(base * np.random.uniform(0.3, 0.6))
    return max(1, base)


def generate_dataset(n_records: int = 5200, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame of synthetic bird migration observations."""
    rng = np.random.default_rng(seed)
    rows = []

    start = pd.Timestamp("2018-01-01")
    end   = pd.Timestamp("2023-12-31")
    date_range_days = (end - start).days

    for _ in range(n_records):
        species = rng.choice(SPECIES)
        preferred_regions = _SPECIES_REGION_BIAS[species]
        eligible = [loc for loc in LOCATIONS if loc["region"] in preferred_regions]
        if not eligible:
            eligible = LOCATIONS
        loc = eligible[int(rng.integers(0, len(eligible)))]

        obs_date = start + pd.Timedelta(days=int(rng.integers(0, date_range_days)))
        month    = obs_date.month
        season   = SEASONS[month]
        weather  = str(rng.choice(WEATHER_CONDITIONS))
        temp_c   = round(float(rng.uniform(-5, 35)), 1)
        wind_kph = _wind_speed(weather)
        humidity = int(rng.integers(20, 95))
        count    = _migration_count(species, month, weather, loc["lat"])

        # Noise in coordinates (±0.05°)
        lat_obs  = round(loc["lat"] + float(rng.uniform(-0.05, 0.05)), 4)
        lon_obs  = round(loc["lon"] + float(rng.uniform(-0.05, 0.05)), 4)

        is_peak  = 1 if month in _SPECIES_PEAK_MONTHS.get(species, []) else 0

        rows.append({
            "date":           obs_date.strftime("%Y-%m-%d"),
            "year":           obs_date.year,
            "month":          month,
            "season":         season,
            "species":        species,
            "location":       loc["name"],
            "region":         loc["region"],
            "latitude":       lat_obs,
            "longitude":      lon_obs,
            "weather":        weather,
            "temperature_c":  temp_c,
            "wind_kph":       wind_kph,
            "humidity_pct":   humidity,
            "count":          count,
            "is_peak_season": is_peak,
        })

    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df
