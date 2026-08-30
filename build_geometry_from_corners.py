#!/usr/bin/env python3
"""
build_geometry_from_corners.py
Reads circuit_corners.json, computes segments, and adds elevation_change_m.
Outputs track_geometry_official.json in the main folder.
"""

import json
import math
import os
import numpy as np

# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------
INPUT_JSON = 'data/circuit/circuit_corners.json'
ELEVATION_DIR = 'data/circuit/elevation'
OUTPUT_JSON = 'track_geometry_official.json'

MIN_RADIUS = 15.0
MAX_RADIUS = 100.0
MAX_ANGLE = 180.0

# Aliases for circuit names (GP name -> circuit key used in circuit_corners.json)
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

# ------------------------------------------------------------
# UTILITY FUNCTIONS
# ------------------------------------------------------------
def distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def compute_radius(prev, curr, nxt):
    """Circumradius of triangle formed by three points."""
    a = distance(prev, curr)
    b = distance(curr, nxt)
    c = distance(prev, nxt)
    if a < 1e-6 or b < 1e-6 or c < 1e-6:
        return 50.0
    area = abs((curr[0] - prev[0]) * (nxt[1] - prev[1]) -
               (curr[1] - prev[1]) * (nxt[0] - prev[0])) / 2.0
    if area < 1e-6:
        return 50.0
    R = (a * b * c) / (4.0 * area)
    return min(max(R, MIN_RADIUS), MAX_RADIUS)

def compute_turn_angle(prev_angle, curr_angle):
    """Unsigned turn angle between two heading directions (deg)."""
    delta = (curr_angle - prev_angle + 180.0) % 360.0 - 180.0
    return abs(delta)

def load_elevation_profile(circuit_name):
    """
    Search for an elevation JSON file matching the circuit name in ELEVATION_DIR.
    Returns dict with 'distance' (list) and 'elevation' (list) or None if not found.
    """
    if not os.path.exists(ELEVATION_DIR):
        return None

    # Try exact name, alias, and partial matches
    candidates = []
    for fname in os.listdir(ELEVATION_DIR):
        if fname.endswith('.json'):
            path = os.path.join(ELEVATION_DIR, fname)
            with open(path, 'r') as f:
                data = json.load(f)
                candidates.append((data.get('circuit_name', ''), data))

    # First, direct match on circuit_name
    for name, data in candidates:
        if name.lower() == circuit_name.lower():
            return data

    # Alias match
    alias = TRACK_NAME_ALIASES.get(circuit_name)
    if alias:
        for name, data in candidates:
            if name.lower() == alias.lower():
                return data

    # Partial match
    for name, data in candidates:
        if circuit_name.lower() in name.lower() or name.lower() in circuit_name.lower():
            return data

    return None

def add_elevation_to_segments(segments, elevation_profile):
    """
    For each segment, compute elevation_change_m using interpolation.
    The segment list must be in order of travel, and lengths are known.
    """
    cumulative = 0.0
    new_segments = []
    distances = elevation_profile['distance']
    elevations = elevation_profile['elevation']

    for seg in segments:
        # Compute segment length in meters
        if seg['type'] == 'straight':
            seg_len = seg['length_m']
        else:  # corner
            seg_len = seg['radius_m'] * math.radians(seg['angle_deg'])

        start_dist = cumulative
        end_dist = start_dist + seg_len

        elev_start = np.interp(start_dist, distances, elevations)
        elev_end = np.interp(end_dist, distances, elevations)

        seg['elevation_change_m'] = elev_end - elev_start
        cumulative = end_dist
        new_segments.append(seg)
    return new_segments

# ------------------------------------------------------------
# SEGMENT BUILDING
# ------------------------------------------------------------
def build_segments(corners):
    if len(corners) < 2:
        return []

    corners = sorted(corners, key=lambda x: x['Number'])
    n = len(corners)

    # Compute radii for all corners
    radii = []
    for i, corner in enumerate(corners):
        prev = (corners[i-1]['X'], corners[i-1]['Y']) if i > 0 else (corners[-1]['X'], corners[-1]['Y'])
        curr = (corner['X'], corner['Y'])
        nxt = (corners[(i+1) % n]['X'], corners[(i+1) % n]['Y'])
        radii.append(compute_radius(prev, curr, nxt))

    # Compute turn angles from heading differences
    turn_angles = []
    for i, corner in enumerate(corners):
        if i == 0:
            prev_angle = corners[-1]['Angle']
        else:
            prev_angle = corners[i-1]['Angle']
        curr_angle = corner['Angle']
        turn_angles.append(compute_turn_angle(prev_angle, curr_angle))

    segments = []

    # Initial straight to first corner
    if corners[0]['Distance'] > 0:
        segments.append({
            "type": "straight",
            "length_m": round(corners[0]['Distance'], 1)
        })

    for i, corner in enumerate(corners):
        radius = radii[i]
        angle_deg = min(turn_angles[i], MAX_ANGLE)
        angle_rad = math.radians(angle_deg)

        segments.append({
            "type": "corner",
            "radius_m": round(radius, 1),
            "angle_deg": round(angle_deg, 1)
        })

        # Straight between current and next corner
        if i < n - 1:
            next_i = i + 1
            next_radius = radii[next_i]
            next_angle = min(turn_angles[next_i], MAX_ANGLE)

            raw_straight = corners[next_i]['Distance'] - corner['Distance']

            arc_current = radius * angle_rad / 2.0
            arc_next = next_radius * math.radians(next_angle) / 2.0
            straight_len = raw_straight - arc_current - arc_next

            if straight_len > 5.0:
                segments.append({
                    "type": "straight",
                    "length_m": round(max(0.0, straight_len), 1)
                })

    return segments

# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------
def main():
    print("🏁 Building track geometry with elevation from FastF1 corner data")

    with open(INPUT_JSON, 'r') as f:
        data = json.load(f)

    result = {}
    for circuit_name, corners in data.items():
        if not corners:
            continue
        segments = build_segments(corners)

        # Load elevation profile for this circuit
        elev = load_elevation_profile(circuit_name)
        if elev:
            segments = add_elevation_to_segments(segments, elev)
            print(f"✅ {circuit_name}: {len(segments)} segments (elevation added)")
        else:
            print(f"⚠️ {circuit_name}: {len(segments)} segments (no elevation data found)")

        result[circuit_name] = {"segments": segments}

    with open(OUTPUT_JSON, 'w') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"\n✅ Saved to {OUTPUT_JSON}")

if __name__ == "__main__":
    main()