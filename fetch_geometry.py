#!/usr/bin/env python3
"""
fetch_geometry.py – Fetch official circuit corner data for a given year/round.
Usage: python fetch_geometry.py YEAR ROUND
"""

import sys
import os
import json
import fastf1 as ff1
import time

# Enable FastF1 cache
ff1.Cache.enable_cache('cache')

OUTPUT_CSV_DIR = 'data/circuit/corners'
OUTPUT_JSON = 'data/circuit/circuit_corners.json'
os.makedirs(OUTPUT_CSV_DIR, exist_ok=True)

def main():
    if len(sys.argv) != 3:
        print("Usage: python fetch_geometry.py YEAR ROUND")
        sys.exit(1)

    year = int(sys.argv[1])
    round_num = int(sys.argv[2])

    print(f"📐 Fetching circuit geometry for {year} Round {round_num} ...")
    try:
        session = ff1.get_session(year, round_num, 'R')
        session.load()
        circuit_info = session.get_circuit_info()
    except Exception as e:
        print(f"❌ Failed to load circuit info: {e}")
        sys.exit(1)

    corners_df = circuit_info.corners
    if corners_df is None or corners_df.empty:
        print("⚠️ No corner data found.")
        sys.exit(1)

    circuit_name = session.event['EventName']
    print(f"✅ Circuit: {circuit_name}")
    print(f"   Corners: {len(corners_df)}")
    print(f"   Available columns: {list(corners_df.columns)}")

    # Print first few rows of all columns
    print(corners_df.head().to_string(index=False))

    # Save full corners DataFrame to CSV
    safe_name = circuit_name.replace(" ", "_")
    csv_path = os.path.join(OUTPUT_CSV_DIR, f'{safe_name}_{year}_r{round_num:02d}.csv')
    corners_df.to_csv(csv_path, index=False)
    print(f"✅ Corners CSV saved to {csv_path}")

    # Append to JSON (store all columns)
    data = {}
    if os.path.exists(OUTPUT_JSON):
        with open(OUTPUT_JSON, 'r', encoding='utf-8') as f:
            data = json.load(f)

    corners_list = corners_df.to_dict(orient='records')
    data[circuit_name] = corners_list

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✅ Appended to {OUTPUT_JSON}")

    time.sleep(1)

if __name__ == "__main__":
    main()