#!/usr/bin/env python3
"""
fetch_elevation.py – Fetch track elevation profile from FastF1 telemetry.
Usage: python fetch_elevation.py YEAR ROUND
"""

import sys
import os
import fastf1 as ff1
import numpy as np
import pandas as pd
import json

ff1.Cache.enable_cache('cache')

OUTPUT_DIR = 'data/circuit/elevation'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    if len(sys.argv) != 3:
        print("Usage: python fetch_elevation.py YEAR ROUND")
        sys.exit(1)

    year = int(sys.argv[1])
    round_num = int(sys.argv[2])

    print(f"📈 Fetching elevation data for {year} R{round_num}...")
    session = ff1.get_session(year, round_num, 'R')
    session.load(laps=True, telemetry=True, weather=False, messages=False)

    # Pick a fast lap (e.g., fastest overall) to get track centerline
    fastest_lap = session.laps.pick_fastest()
    if fastest_lap is None:
        print("❌ No fast lap found.")
        sys.exit(1)

    # Get telemetry for that lap
    tel = fastest_lap.get_telemetry()
    if tel.empty:
        print("❌ No telemetry data.")
        sys.exit(1)

    # Compute distance along track using cumulative distance between points
    # tel columns: X, Y, Z, Distance (if available)
    if 'Distance' not in tel.columns:
        # Calculate distance from X,Y
        tel['Distance'] = np.cumsum(np.hypot(np.diff(tel['X'], prepend=tel['X'].iloc[0]),
                                             np.diff(tel['Y'], prepend=tel['Y'].iloc[0])))

    # Sample every ~5 meters to reduce size
    tel = tel.iloc[::5, :]   # adjust step as needed

    # Save elevation profile
    circuit_name = session.event['EventName']
    output = {
        'circuit_name': circuit_name,
        'distance': tel['Distance'].tolist(),
        'elevation': tel['Z'].tolist()
    }
    filename = os.path.join(OUTPUT_DIR, f'{circuit_name.replace(" ", "_")}_{year}_r{round_num:02d}.json')
    with open(filename, 'w') as f:
        json.dump(output, f)
    print(f"✅ Saved elevation to {filename}")

if __name__ == "__main__":
    main()