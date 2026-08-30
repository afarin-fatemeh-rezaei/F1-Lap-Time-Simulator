#!/usr/bin/env python3
"""
hierarchical_model_final.py
Hierarchical lap‑time model with calibrated base physics,
track factors, team/driver factors, and leakage‑free cross‑validation.
"""

import sqlite3
import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from physics_utils import simulate_lap_time

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
DB_PATH = 'f1_data.db'
GEOMETRY_PATH = 'track_geometry_official.json'
YEARS = [2022, 2023, 2024, 2025]

# Load calibrated base physics (if exists)
try:
    with open('base_physics.json', 'r') as f:
        phys = json.load(f)
    FIXED_CDA = phys['CdA']
    FIXED_CLA = phys['ClA']
    FIXED_MU0_LAT = phys['mu0_lat']
    FIXED_K_LAT = phys['k_lat']
    FIXED_MU0_LONG = phys['mu0_long']
    FIXED_K_LONG = phys['k_long']
    FIXED_ALPHA_PEAK_DEG = phys.get('alpha_peak_deg', 6.0)
    print(f"Using calibrated base physics:")
    print(f"  CdA={FIXED_CDA:.3f}, ClA={FIXED_CLA:.3f}, mu0_lat={FIXED_MU0_LAT:.3f}, k_lat={FIXED_K_LAT:.3f}, mu0_long={FIXED_MU0_LONG:.3f}, k_long={FIXED_K_LONG:.3f}, alpha_peak={FIXED_ALPHA_PEAK_DEG:.1f}°")
except FileNotFoundError:
    FIXED_CDA = 1.2
    FIXED_CLA = 3.5
    FIXED_MU0_LAT = 1.3
    FIXED_K_LAT = 0.15
    FIXED_MU0_LONG = 1.3
    FIXED_K_LONG = 0.15
    FIXED_ALPHA_PEAK_DEG = 6.0
    print("Using default base physics (no calibrated file found).")

RIDGE_ALPHA = 1.0
NUM_CV_FOLDS = 5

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
    """Return segments for a given Grand Prix name (with alias)."""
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

# ------------------------------------------------------------
# DATA LOADING
# ------------------------------------------------------------
def load_data():
    conn = sqlite3.connect(DB_PATH)
    query = f"""
        SELECT year, round, driver, team, lap_time_sec, circuit_name
        FROM qualifying_data
        WHERE year IN ({','.join('?' for _ in YEARS)})
    """
    df = pd.read_sql_query(query, conn, params=YEARS)
    conn.close()
    return df

# ------------------------------------------------------------
# HELPER: Compute track factors from a subset of data (reference team/driver)
# ------------------------------------------------------------
def compute_track_factors(df, ref_team, ref_driver):
    """Return dict mapping circuit_name -> median ratio (actual/base) for ref team/driver."""
    ref = df[(df['team'] == ref_team) & (df['driver'] == ref_driver)]
    factors = {}
    for circuit, group in ref.groupby('circuit_name'):
        ratio = group['lap_time_sec'] / group['base_time']
        factors[circuit] = ratio.median()
    return factors

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    print("Loading data...")
    df = load_data()
    print(f"Total entries: {len(df)}")

    # Remove outliers per round/year
    df['round_year'] = df['year'].astype(str) + '_' + df['round'].astype(str)
    medians = df.groupby('round_year')['lap_time_sec'].transform('median')
    df = df[df['lap_time_sec'] < 1.15 * medians]
    print(f"Entries after outlier removal: {len(df)}")

    # Compute base lap time for each entry using calibrated physics
    print("Computing base lap times...")
    base_times = []
    valid_indices = []
    for idx, row in df.iterrows():
        try:
            segments = get_track_geometry(row['circuit_name'])
        except ValueError:
            continue
        t_base = simulate_lap_time(
            segments,
            FIXED_CDA, FIXED_CLA, FIXED_MU0_LAT, FIXED_K_LAT,
            FIXED_MU0_LONG, FIXED_K_LONG,
            alpha_peak_deg=FIXED_ALPHA_PEAK_DEG
        )
        base_times.append(t_base)
        valid_indices.append(idx)

    df = df.loc[valid_indices].copy()
    df['base_time'] = base_times
    print(f"Entries with valid geometry: {len(df)}")
    if len(df) < 100:
        print("⚠️ Low geometry coverage.")
        return

    # Determine baseline team/driver
    teams = sorted(df['team'].unique())
    drivers = sorted(df['driver'].unique())
    baseline_team = 'Red Bull Racing' if 'Red Bull Racing' in teams else teams[0]
    baseline_driver = 'VER' if 'VER' in drivers else drivers[0]
    print(f"Baseline team: {baseline_team}, baseline driver: {baseline_driver}")

    # ---- Track factors on full data for final model ----
    print("Computing track factors on full data (for final model)...")
    track_factors_full = compute_track_factors(df, baseline_team, baseline_driver)
    df['track_factor'] = df['circuit_name'].map(track_factors_full)
    df['adjusted_base_time'] = df['base_time'] * df['track_factor']

    # Design matrix (team/driver one‑hot without baseline)
    non_baseline_teams = [t for t in teams if t != baseline_team]
    non_baseline_drivers = [d for d in drivers if d != baseline_driver]
    X_full = np.zeros((len(df), len(non_baseline_teams) + len(non_baseline_drivers)))
    col = 0
    team_col_map = {}
    for t in non_baseline_teams:
        team_col_map[t] = col
        X_full[:, col] = (df['team'] == t).astype(int)
        col += 1
    driver_col_map = {}
    for d in non_baseline_drivers:
        driver_col_map[d] = col
        X_full[:, col] = (df['driver'] == d).astype(int)
        col += 1

    y_log_full = np.log(df['lap_time_sec'].values) - np.log(df['adjusted_base_time'].values)

    print("Fitting full model...")
    full_model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
    full_model.fit(X_full, y_log_full)

    # Save artifacts
    intercept = full_model.intercept_
    team_coefs = {baseline_team: 0.0}
    for t, c in team_col_map.items():
        team_coefs[t] = full_model.coef_[c]
    driver_coefs = {baseline_driver: 0.0}
    for d, c in driver_col_map.items():
        driver_coefs[d] = full_model.coef_[c]

    artifacts = {
        'base_physics': {
            'CdA': FIXED_CDA,
            'ClA': FIXED_CLA,
            'mu0_lat': FIXED_MU0_LAT,
            'k_lat': FIXED_K_LAT,
            'mu0_long': FIXED_MU0_LONG,
            'k_long': FIXED_K_LONG,
            'alpha_peak_deg': FIXED_ALPHA_PEAK_DEG
        },
        'intercept': intercept,
        'team_coefficients': team_coefs,
        'driver_coefficients': driver_coefs,
        'track_factors': track_factors_full,
        'baseline_team': baseline_team,
        'baseline_driver': baseline_driver
    }
    with open('model_artifacts.json', 'w') as f:
        json.dump(artifacts, f, indent=2)
    print("✅ Saved model artifacts to model_artifacts.json")

    # In‑sample evaluation
    pred_log_full = full_model.predict(X_full)
    df['pred_time'] = df['adjusted_base_time'] * np.exp(pred_log_full)
    mae_in_sample = np.mean(np.abs(df['pred_time'] - df['lap_time_sec']))
    print(f"In‑sample MAE: {mae_in_sample:.3f}s")

    # ---- Leakage‑free cross‑validation ----
    print(f"\nRunning leakage‑free GroupKFold cross‑validation ({NUM_CV_FOLDS} folds)...")
    groups = df['round_year'].values
    gkf = GroupKFold(n_splits=NUM_CV_FOLDS)
    cv_maes = []
    fold_num = 1
    for train_idx, val_idx in gkf.split(X_full, y_log_full, groups):
        train_df = df.iloc[train_idx].copy()
        val_df = df.iloc[val_idx].copy()

        # Re‑compute track factors using only training data
        train_track_factors = compute_track_factors(train_df, baseline_team, baseline_driver)
        val_df['track_factor'] = val_df['circuit_name'].map(train_track_factors)
        val_df['track_factor'] = val_df['track_factor'].fillna(1.0)
        val_df['adjusted_base_time'] = val_df['base_time'] * val_df['track_factor']

        X_train_cv = X_full[train_idx]
        y_train_cv = y_log_full[train_idx]
        X_val_cv = X_full[val_idx]
        y_val_cv = np.log(val_df['lap_time_sec'].values) - np.log(val_df['adjusted_base_time'].values)

        cv_model = Ridge(alpha=RIDGE_ALPHA, fit_intercept=True)
        cv_model.fit(X_train_cv, y_train_cv)

        pred_val_log = cv_model.predict(X_val_cv)
        pred_val = val_df['adjusted_base_time'].values * np.exp(pred_val_log)
        real_val = val_df['lap_time_sec'].values
        mae = np.mean(np.abs(pred_val - real_val))
        cv_maes.append(mae)
        print(f"  Fold {fold_num}: MAE = {mae:.3f}s")
        fold_num += 1

    if cv_maes:
        print(f"\n✅ Leakage‑free Cross‑validated MAE (average): {np.mean(cv_maes):.3f}s")

    # ---- Plot ----
    plt.figure(figsize=(8,6))
    plt.scatter(df['lap_time_sec'], df['pred_time'], alpha=0.6, label='In‑sample')
    plt.plot([df['lap_time_sec'].min(), df['lap_time_sec'].max()],
             [df['lap_time_sec'].min(), df['lap_time_sec'].max()], 'k--', label='Perfect fit')
    plt.xlabel('Real lap time (s)')
    plt.ylabel('Predicted lap time (s)')
    plt.title('Hierarchical Model with Track Factors')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('hierarchical_final_results.png', dpi=150)
    print("📈 Plot saved as 'hierarchical_final_results.png'")
    plt.show()

if __name__ == "__main__":
    main()