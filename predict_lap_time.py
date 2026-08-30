#!/usr/bin/env python3
"""
predict_lap_time.py
Predict a lap time using the saved hierarchical model artifacts.
Includes fuzzy matching for driver, team, and circuit names.
"""

import json
import math
import unicodedata
import difflib
from physics_utils import simulate_lap_time

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------
GEOMETRY_PATH = 'track_geometry_official.json'
ARTIFACTS_PATH = 'model_artifacts.json'

# Full aliases (Grand Prix name -> circuit key)
TRACK_NAME_ALIASES = {
    "Mexican Grand Prix": "Mexico City Grand Prix",
    "Brazilian Grand Prix": "Sao Paulo Grand Prix",
    "Las Vegas Grand Prix": "Las Vegas Strip Street Circuit",
    "Miami Grand Prix": "Miami International Autodrome",
    "Qatar Grand Prix": "Losail International Circuit",
    "Saudi Arabian Grand Prix": "Jeddah Corniche Circuit",
    "United States Grand Prix": "Circuit of the Americas",
    "Emilia Romagna Grand Prix": "Autodromo Enzo e Dino Ferrari",
    "Dutch Grand Prix": "Circuit Park Zandvoort",
    "Belgian Grand Prix": "Circuit de Spa-Francorchamps",
    "Azerbaijan Grand Prix": "Baku City Circuit",
    "Singapore Grand Prix": "Marina Bay Street Circuit",
    "Japanese Grand Prix": "Suzuka Circuit",
    "Australian Grand Prix": "Albert Park Grand Prix Circuit",
    "Spanish Grand Prix": "Circuit de Barcelona-Catalunya",
    "Monaco Grand Prix": "Circuit de Monaco",
    "Canadian Grand Prix": "Circuit Gilles Villeneuve",
    "Austrian Grand Prix": "Red Bull Ring",
    "French Grand Prix": "Circuit Paul Ricard",
    "Hungarian Grand Prix": "Hungaroring",
    "British Grand Prix": "Silverstone Circuit",
    "Italian Grand Prix": "Autodromo Nazionale di Monza",
    "Abu Dhabi Grand Prix": "Yas Marina Circuit",
    "Bahrain Grand Prix": "Bahrain International Circuit",
    "Chinese Grand Prix": "Shanghai International Circuit",
}

# Short / common names -> official Grand Prix name
SHORT_NAME_ALIASES = {
    "monza": "Italian Grand Prix",
    "silverstone": "British Grand Prix",
    "spa": "Belgian Grand Prix",
    "monaco": "Monaco Grand Prix",
    "baku": "Azerbaijan Grand Prix",
    "jeddah": "Saudi Arabian Grand Prix",
    "miami": "Miami Grand Prix",
    "bahrain": "Bahrain Grand Prix",
    "australia": "Australian Grand Prix",
    "melbourne": "Australian Grand Prix",
    "imola": "Emilia Romagna Grand Prix",
    "canada": "Canadian Grand Prix",
    "montreal": "Canadian Grand Prix",
    "austria": "Austrian Grand Prix",
    "red bull ring": "Austrian Grand Prix",
    "hungary": "Hungarian Grand Prix",
    "hungaroring": "Hungarian Grand Prix",
    "singapore": "Singapore Grand Prix",
    "japan": "Japanese Grand Prix",
    "suzuka": "Japanese Grand Prix",
    "usa": "United States Grand Prix",
    "cota": "United States Grand Prix",
    "mexico": "Mexican Grand Prix",
    "brazil": "Brazilian Grand Prix",
    "interlagos": "Brazilian Grand Prix",
    "abu dhabi": "Abu Dhabi Grand Prix",
    "yas marina": "Abu Dhabi Grand Prix",
    "china": "Chinese Grand Prix",
    "shanghai": "Chinese Grand Prix",
    "las vegas": "Las Vegas Grand Prix",
    "vegas": "Las Vegas Grand Prix",
    "qatar": "Qatar Grand Prix",
    "losail": "Qatar Grand Prix",
}

# ------------------------------------------------------------
# LOAD GEOMETRY
# ------------------------------------------------------------
with open(GEOMETRY_PATH, 'r') as f:
    TRACK_GEOMETRY = json.load(f)

def normalize_text(s):
    """Remove accents and lowercase for robust matching."""
    s = s.strip().lower()
    s = unicodedata.normalize('NFKD', s)
    s = ''.join(c for c in s if not unicodedata.combining(c))
    return s

def get_track_geometry(track_name):
    """Return segments for a circuit name or Grand Prix name."""
    # Convert short name if needed
    gp_name = SHORT_NAME_ALIASES.get(track_name.lower(), track_name)

    # Normalized versions for comparison
    gp_name_norm = normalize_text(gp_name)

    # 1. Direct match after normalization
    for name, data in TRACK_GEOMETRY.items():
        if normalize_text(name) == gp_name_norm:
            return data['segments']

    # 2. Alias match (using original alias dictionary)
    alias = TRACK_NAME_ALIASES.get(gp_name)
    if alias:
        alias_norm = normalize_text(alias)
        for name, data in TRACK_GEOMETRY.items():
            if normalize_text(name) == alias_norm:
                return data['segments']

    # 3. Partial match after normalization
    for name, data in TRACK_GEOMETRY.items():
        name_norm = normalize_text(name)
        if gp_name_norm in name_norm or name_norm in gp_name_norm:
            return data['segments']

    raise ValueError(f"Track geometry not found for '{track_name}'")
# ------------------------------------------------------------
# LOAD MODEL ARTIFACTS
# ------------------------------------------------------------
with open(ARTIFACTS_PATH, 'r') as f:
    ARTIFACTS = json.load(f)

BASE_PHYS = ARTIFACTS['base_physics']
INTERCEPT = ARTIFACTS['intercept']
TEAM_COEFS = ARTIFACTS['team_coefficients']
DRIVER_COEFS = ARTIFACTS['driver_coefficients']
TRACK_FACTORS = ARTIFACTS['track_factors']

# ------------------------------------------------------------
# FUZZY MATCHING HELPER
# ------------------------------------------------------------
def fuzzy_match(query, options, cutoff=0.6):
    query_lower = query.lower()
    # Exact match (case-insensitive)
    for opt in options:
        if opt.lower() == query_lower:
            return opt
    # Fuzzy match
    matches = difflib.get_close_matches(query, options, n=1, cutoff=cutoff)
    if matches:
        return matches[0]
    return None

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    print("🏎️  F1 Lap Time Predictor")
    print("=" * 40)

    valid_drivers = list(DRIVER_COEFS.keys())
    valid_teams = list(TEAM_COEFS.keys())
    valid_circuits = list(TRACK_FACTORS.keys())
    combined_circuit_options = valid_circuits + list(SHORT_NAME_ALIASES.keys())

    # Driver input
    driver_input = input("Driver code (e.g., VER, HAM): ").strip().upper()
    driver = fuzzy_match(driver_input, valid_drivers)
    if driver is None:
        print(f"⚠️ Driver '{driver_input}' not found. Using baseline driver.")
        driver = ARTIFACTS.get('baseline_driver', 'VER')
    else:
        print(f"   Matched driver: {driver}")

    # Team input
    team_input = input("Team name (e.g., Red Bull Racing, Ferrari): ").strip()
    team = fuzzy_match(team_input, valid_teams)
    if team is None:
        print(f"⚠️ Team '{team_input}' not found. Using baseline team.")
        team = ARTIFACTS.get('baseline_team', 'Red Bull Racing')
    else:
        print(f"   Matched team: {team}")

    # Circuit input
    circuit_input = input("Circuit (e.g., Silverstone, Monza): ").strip()
    circuit = None
    # First try short alias
    if circuit_input.lower() in SHORT_NAME_ALIASES:
        circuit = SHORT_NAME_ALIASES[circuit_input.lower()]
        print(f"   Matched circuit: {circuit}")
    else:
        # Fuzzy match against official names and short aliases
        match = fuzzy_match(circuit_input, combined_circuit_options)
        if match:
            if match in SHORT_NAME_ALIASES:
                circuit = SHORT_NAME_ALIASES[match]
            else:
                circuit = match
            print(f"   Matched circuit: {circuit}")
        else:
            print(f"⚠️ Circuit '{circuit_input}' not found.")
            return

    # Get coefficients
    driver_coef = DRIVER_COEFS.get(driver, 0.0)
    team_coef = TEAM_COEFS.get(team, 0.0)

    # Track factor
    track_factor = TRACK_FACTORS.get(circuit, 1.0)
    if track_factor == 1.0 and circuit not in TRACK_FACTORS:
        print(f"⚠️ Circuit '{circuit}' not in track factors; using 1.0.")

    # Load geometry
    try:
        segments = get_track_geometry(circuit)
    except ValueError as e:
        print(f"❌ {e}")
        return

    # Simulate base time with all parameters, including alpha_peak_deg
    base_time = simulate_lap_time(
        segments,
        BASE_PHYS['CdA'],
        BASE_PHYS['ClA'],
        BASE_PHYS['mu0_lat'],
        BASE_PHYS['k_lat'],
        BASE_PHYS['mu0_long'],
        BASE_PHYS['k_long'],
        alpha_peak_deg=BASE_PHYS.get('alpha_peak_deg', 6.0)
    )

    # Log prediction
    log_pred = math.log(base_time) + math.log(track_factor) + INTERCEPT + team_coef + driver_coef
    pred_time = math.exp(log_pred)

    print("\n📊 Prediction")
    print(f"   Circuit: {circuit}")
    print(f"   Driver:  {driver}")
    print(f"   Team:    {team}")
    print(f"   Predicted lap time: {pred_time:.3f} s")

if __name__ == "__main__":
    main()