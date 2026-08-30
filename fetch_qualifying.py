#!/usr/bin/env python3
"""
fetch_qualifying.py – Fetch qualifying fastest laps for a given year and round.
Usage: python fetch_qualifying.py YEAR ROUND
"""

import sys
import os
import fastf1 as ff1
import time

# Enable FastF1 cache to reduce API calls
ff1.Cache.enable_cache('cache')

OUTPUT_DIR = 'data/raw'
os.makedirs(OUTPUT_DIR, exist_ok=True)

def main():
    if len(sys.argv) != 3:
        print("Usage: python fetch_qualifying.py YEAR ROUND")
        sys.exit(1)

    year = int(sys.argv[1])
    round_num = int(sys.argv[2])

    print(f"📥 Fetching qualifying data for {year} Round {round_num} ...")
    try:
        session = ff1.get_session(year, round_num, 'Q')
        session.load(laps=True, telemetry=False, weather=False, messages=False)
    except Exception as e:
        print(f"❌ Failed to load session: {e}")
        sys.exit(1)

    laps = session.laps
    if laps is None or laps.empty:
        print("⚠️ No lap data found.")
        sys.exit(1)

    # Keep only drivers who set a valid lap time
    laps = laps.dropna(subset=['LapTime']).copy()
    if laps.empty:
        print("⚠️ No valid lap times.")
        sys.exit(1)

    # Convert LapTime to seconds
    laps['LapTime_sec'] = laps['LapTime'].dt.total_seconds()

    # For each driver, keep their fastest lap
    fastest = laps.loc[laps.groupby('Driver')['LapTime_sec'].idxmin()].reset_index(drop=True)

    # Select useful columns
    columns = [
        'Driver', 'Team', 'LapTime', 'LapTime_sec',
        'Compound', 'TyreLife', 'TrackStatus', 'IsPersonalBest'
    ]
    fastest = fastest[columns]

    # Save to CSV
    filename = os.path.join(OUTPUT_DIR, f'qualifying_{year}_r{round_num:02d}.csv')
    fastest.to_csv(filename, index=False)
    print(f"✅ Saved {len(fastest)} drivers to {filename}")

    # Optional: print quick summary
    print(fastest[['Driver', 'LapTime_sec']].sort_values('LapTime_sec').head(5).to_string(index=False))

    # Small pause to be kind to the API
    time.sleep(1)

if __name__ == "__main__":
    main()