#!/usr/bin/env python3
"""import_qualifying.py – Import qualifying fastest laps into f1_data.db"""

import sqlite3
import pandas as pd
import glob
import os
import re

DB_PATH = 'f1_data.db'

ROUND_MAP = {
    2022: {
        1: "Bahrain Grand Prix", 2: "Saudi Arabian Grand Prix", 3: "Australian Grand Prix",
        4: "Emilia Romagna Grand Prix", 5: "Miami Grand Prix", 6: "Spanish Grand Prix",
        7: "Monaco Grand Prix", 8: "Azerbaijan Grand Prix", 9: "Canadian Grand Prix",
        10: "British Grand Prix", 11: "Austrian Grand Prix", 12: "French Grand Prix",
        13: "Hungarian Grand Prix", 14: "Belgian Grand Prix", 15: "Dutch Grand Prix",
        16: "Italian Grand Prix", 17: "Singapore Grand Prix", 18: "Japanese Grand Prix",
        19: "United States Grand Prix", 20: "Mexican Grand Prix", 21: "Brazilian Grand Prix",
        22: "Abu Dhabi Grand Prix"
    },
    2023: {
        1: "Bahrain Grand Prix", 2: "Saudi Arabian Grand Prix", 3: "Australian Grand Prix",
        4: "Azerbaijan Grand Prix", 5: "Miami Grand Prix", 6: "Monaco Grand Prix",
        7: "Spanish Grand Prix", 8: "Canadian Grand Prix", 9: "Austrian Grand Prix",
        10: "British Grand Prix", 11: "Hungarian Grand Prix", 12: "Belgian Grand Prix",
        13: "Dutch Grand Prix", 14: "Italian Grand Prix", 15: "Singapore Grand Prix",
        16: "Japanese Grand Prix", 17: "Qatar Grand Prix", 18: "United States Grand Prix",
        19: "Mexican Grand Prix", 20: "Brazilian Grand Prix", 21: "Las Vegas Grand Prix",
        22: "Abu Dhabi Grand Prix"
    },
    2024: {
        1: "Bahrain Grand Prix", 2: "Saudi Arabian Grand Prix", 3: "Australian Grand Prix",
        4: "Japanese Grand Prix", 5: "Chinese Grand Prix", 6: "Miami Grand Prix",
        7: "Emilia Romagna Grand Prix", 8: "Monaco Grand Prix", 9: "Canadian Grand Prix",
        10: "Spanish Grand Prix", 11: "Austrian Grand Prix", 12: "British Grand Prix",
        13: "Hungarian Grand Prix", 14: "Belgian Grand Prix", 15: "Dutch Grand Prix",
        16: "Italian Grand Prix", 17: "Azerbaijan Grand Prix", 18: "Singapore Grand Prix",
        19: "United States Grand Prix", 20: "Mexican Grand Prix", 21: "Brazilian Grand Prix",
        22: "Las Vegas Grand Prix", 23: "Qatar Grand Prix", 24: "Abu Dhabi Grand Prix"
    },
    2025: {
        1: "Australian Grand Prix", 2: "Chinese Grand Prix", 3: "Japanese Grand Prix",
        4: "Bahrain Grand Prix", 5: "Saudi Arabian Grand Prix", 6: "Miami Grand Prix",
        7: "Emilia Romagna Grand Prix", 8: "Monaco Grand Prix", 9: "Spanish Grand Prix",
        10: "Canadian Grand Prix", 11: "Austrian Grand Prix", 12: "British Grand Prix",
        13: "Belgian Grand Prix", 14: "Hungarian Grand Prix", 15: "Dutch Grand Prix",
        16: "Italian Grand Prix", 17: "Azerbaijan Grand Prix", 18: "Singapore Grand Prix",
        19: "United States Grand Prix", 20: "Mexican Grand Prix", 21: "Brazilian Grand Prix",
        22: "Las Vegas Grand Prix", 23: "Qatar Grand Prix", 24: "Abu Dhabi Grand Prix"
    }
}

def extract_year_round(filename):
    basename = os.path.basename(filename)
    m = re.search(r'qualifying_(\d{4})_r(\d{2})\.csv', basename)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None

def main():
    print("🏁 Importing qualifying data into f1_data.db")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS qualifying_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            year INTEGER,
            round INTEGER,
            driver TEXT,
            lap_time_sec REAL,
            circuit_name TEXT
        )
    """)
    conn.commit()

    files = glob.glob('data/raw/qualifying_*.csv')
    if not files:
        print("⚠️ No qualifying CSV files found in data/raw/")
        return

    total_inserted = 0
    for file in files:
        year, round_num = extract_year_round(file)
        if year is None or round_num is None:
            print(f"⚠️ Could not parse year/round from {file}, skipping")
            continue

        circuit_name = ROUND_MAP.get(year, {}).get(round_num)
        if not circuit_name:
            print(f"⚠️ No circuit name mapping for {year} R{round_num}, skipping {file}")
            continue

        try:
            df = pd.read_csv(file)
        except Exception as e:
            print(f"❌ Failed to read {file}: {e}")
            continue

        if df.empty or 'Driver' not in df.columns or 'LapTime_sec' not in df.columns:
            print(f"⚠️ Missing required columns in {file}, skipping")
            continue

        fastest = df.loc[df.groupby('Driver')['LapTime_sec'].idxmin()]

        for _, row in fastest.iterrows():
            cursor.execute("""
                INSERT INTO qualifying_data (year, round, driver, lap_time_sec, circuit_name)
                VALUES (?, ?, ?, ?, ?)
            """, (year, round_num, row['Driver'], row['LapTime_sec'], circuit_name))
            total_inserted += 1

        print(f"✅ Imported {len(fastest)} drivers from {os.path.basename(file)} ({circuit_name})")

    conn.commit()
    conn.close()
    print(f"\n✅ Done. Total fastest laps inserted: {total_inserted}")

if __name__ == "__main__":
    main()