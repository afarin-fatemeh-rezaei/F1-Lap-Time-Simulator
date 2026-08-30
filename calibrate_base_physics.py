#!/usr/bin/env python3
"""
calibrate_base_physics.py
Calibrate base physics parameters (CdA, ClA, mu0_lat, k_lat, mu0_long, k_long, alpha_peak_deg)
on a reference team/driver using speed‑dependent downforce, load‑sensitive tyres,
and slip‑angle dependency.
"""

import sqlite3
import json
import math
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from physics_utils import simulate_lap_time

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
DB_PATH = 'f1_data.db'
GEOMETRY_PATH = 'track_geometry_official.json'

REF_TEAM = 'Red Bull Racing'
REF_DRIVER = 'VER'

# Bounds for: CdA, ClA, mu0_lat, k_lat, mu0_long, k_long, alpha_peak_deg
PHYS_BOUNDS = [
    (0.7, 1.6),    # CdA
    (2.0, 6.0),    # ClA
    (0.8, 1.6),    # mu0_lat
    (0.0, 0.4),    # k_lat
    (0.8, 1.6),    # mu0_long
    (0.0, 0.4),    # k_long
    (2.0, 15.0)    # alpha_peak_deg
]

# ------------------------------------------------------------
# LOAD GEOMETRY
# ------------------------------------------------------------
with open(GEOMETRY_PATH, 'r', encoding='utf-8') as f:
    TRACK_GEOMETRY = json.load(f)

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

def get_track_geometry(track_name):
    if track_name in TRACK_GEOMETRY:
        return TRACK_GEOMETRY[track_name]['segments']
    alias = TRACK_NAME_ALIASES.get(track_name)
    if alias and alias in TRACK_GEOMETRY:
        return TRACK_GEOMETRY[alias]['segments']
    for name, data in TRACK_GEOMETRY.items():
        if name.lower() == track_name.lower():
            return data['segments']
    for name, data in TRACK_GEOMETRY.items():
        if track_name.lower() in name.lower() or name.lower() in track_name.lower():
            return data['segments']
    raise ValueError(f"Track geometry not found for {track_name}")

def load_ref_data():
    conn = sqlite3.connect(DB_PATH)
    query = """
        SELECT year, round, driver, lap_time_sec, circuit_name
        FROM qualifying_data
        WHERE driver = ? AND team = ?
    """
    df = pd.read_sql_query(query, conn, params=(REF_DRIVER, REF_TEAM))
    conn.close()
    return df

def objective(x, df):
    CdA, ClA, mu0_lat, k_lat, mu0_long, k_long, alpha_peak_deg = x
    total_error = 0.0
    for _, row in df.iterrows():
        try:
            segments = get_track_geometry(row['circuit_name'])
        except ValueError:
            continue
        t_sim = simulate_lap_time(
            segments,
            CdA, ClA, mu0_lat, k_lat, mu0_long, k_long,
            alpha_peak_deg=alpha_peak_deg
        )
        total_error += abs(t_sim - row['lap_time_sec'])
    return total_error / len(df)

def main():
    print(f"Loading {REF_TEAM} / {REF_DRIVER} data...")
    df = load_ref_data()
    if df.empty:
        print("No data found.")
        return
    print(f"Entries: {len(df)}")

    print("Calibrating base physics with differential evolution...")
    result = differential_evolution(
        objective,
        PHYS_BOUNDS,
        args=(df,),
        maxiter=50,
        popsize=10,
        tol=0.01,
        seed=42,
        disp=True
    )
    best = result.x
    print(f"Optimized parameters:")
    print(f"  CdA = {best[0]:.3f}")
    print(f"  ClA = {best[1]:.3f}")
    print(f"  mu0_lat = {best[2]:.3f}")
    print(f"  k_lat = {best[3]:.3f}")
    print(f"  mu0_long = {best[4]:.3f}")
    print(f"  k_long = {best[5]:.3f}")
    print(f"  alpha_peak_deg = {best[6]:.3f}")
    with open('base_physics.json', 'w') as f:
        json.dump({
            'CdA': best[0],
            'ClA': best[1],
            'mu0_lat': best[2],
            'k_lat': best[3],
            'mu0_long': best[4],
            'k_long': best[5],
            'alpha_peak_deg': best[6]
        }, f, indent=2)
    print("Saved to base_physics.json")

if __name__ == "__main__":
    main()