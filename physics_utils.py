#!/usr/bin/env python3
"""
physics_utils.py – Speed‑dependent downforce, load‑sensitive tyre model,
slip‑angle dependency (linear‑to‑saturation), and elevation effects.
"""

import math
import numpy as np
from scipy.optimize import brentq

# ------------------------------------------------------------
# CONSTANTS
# ------------------------------------------------------------
AIR_DENSITY = 1.225
GRAVITY = 9.81
MASS_KG = 798.0
POWER_KW = 700.0
ROLLING_RESISTANCE_COEFF = 0.04
DT = 0.05
MIN_CORNER_RADIUS = 10.0
FIXED_CORNER_PENALTY = 0.2
MAX_BRAKING_DECEL = 49.0          # 5g

# Reference vertical load for Pacejka load sensitivity
FZ_REF = MASS_KG * GRAVITY        # ≈ 7828 N

# ------------------------------------------------------------
# LOAD‑SENSITIVE FRICTION COEFFICIENTS
# ------------------------------------------------------------
def friction_lat(Fz, mu0_lat, k_lat):
    """Load‑sensitive lateral friction coefficient."""
    return mu0_lat * (1.0 - k_lat * (Fz / FZ_REF - 1.0))

def friction_long(Fz, mu0_long, k_long):
    """Load‑sensitive longitudinal friction coefficient."""
    return mu0_long * (1.0 - k_long * (Fz / FZ_REF - 1.0))

# ------------------------------------------------------------
# TYRE LATERAL FORCE MODEL (linear‑to‑saturation)
# ------------------------------------------------------------
def lateral_force(slip_angle_rad, Fz, mu0_lat, k_lat, alpha_peak_rad):
    """
    Lateral force as function of slip angle, load, and friction.
    Uses a linear increase until alpha_peak, then saturation at peak force.
    """
    mu_peak = friction_lat(Fz, mu0_lat, k_lat)
    F_peak = mu_peak * Fz

    if abs(slip_angle_rad) <= alpha_peak_rad:
        return F_peak * (slip_angle_rad / alpha_peak_rad)
    else:
        # Beyond peak slip, force saturates
        return F_peak * math.copysign(1.0, slip_angle_rad)

# ------------------------------------------------------------
# AERODYNAMICS
# ------------------------------------------------------------
def downforce_force(ClA, v):
    return 0.5 * AIR_DENSITY * ClA * v**2

def max_speed(CdA, power_kw, mass_kg):
    """Top speed on straight (m/s) balancing power, drag, and rolling resistance."""
    rho = AIR_DENSITY
    g = GRAVITY
    m = mass_kg
    P = power_kw * 1000.0
    F_roll = ROLLING_RESISTANCE_COEFF * m * g

    def f(v):
        if v <= 0:
            return -F_roll
        return P / v - 0.5 * rho * CdA * v**2 - F_roll

    v_low, v_high = 1.0, 150.0
    if f(v_low) < 0:
        return v_low
    if f(v_high) > 0:
        return v_high
    for _ in range(100):
        v_mid = (v_low + v_high) / 2.0
        if f(v_mid) > 0:
            v_low = v_mid
        else:
            v_high = v_mid
    return (v_low + v_high) / 2.0

# ------------------------------------------------------------
# CORNERING SPEED (with slip angle dependency)
# ------------------------------------------------------------
def corner_speed(radius_m, mu0_lat, k_lat, ClA, mass_kg=MASS_KG,
                 slope_angle=0.0, alpha_peak_rad=math.radians(6.0)):
    """
    Maximum speed through a constant‑radius corner.
    Uses load‑sensitive friction and slip angle saturation.
    The driver operates at alpha_peak, producing peak lateral force.
    """
    r = max(radius_m, MIN_CORNER_RADIUS)
    g = GRAVITY
    m = mass_kg
    g_normal = g * math.cos(slope_angle)

    def balance(v):
        Fz = m * g_normal + downforce_force(ClA, v)
        F_available = lateral_force(alpha_peak_rad, Fz, mu0_lat, k_lat, alpha_peak_rad)
        required = m * v**2 / r
        return F_available - required

    # Bracket solution: lower bound 1 m/s, upper bound 120 m/s
    v_low = 1.0
    v_high = 120.0

    f_low = balance(v_low)
    f_high = balance(v_high)

    if f_low < 0:
        return v_low                    # even at 1 m/s grip insufficient
    if f_high > 0:
        return v_high                   # grip still positive up to 120 m/s

    try:
        v_root = brentq(balance, v_low, v_high, xtol=1e-6)
        return v_root
    except ValueError:
        # Fallback to bisection
        for _ in range(100):
            v_mid = (v_low + v_high) / 2.0
            f_mid = balance(v_mid)
            if f_mid > 0:
                v_low = v_mid
            else:
                v_high = v_mid
        return (v_low + v_high) / 2.0

# ------------------------------------------------------------
# BRAKING DECELERATION (with load‑sensitive grip and slope)
# ------------------------------------------------------------
def braking_decel(mu0_long, k_long, ClA, v, slope_angle=0.0, mass_kg=MASS_KG):
    """Maximum braking deceleration (m/s²) considering downforce and slope."""
    Fz = mass_kg * GRAVITY * math.cos(slope_angle) + downforce_force(ClA, v)
    mu = friction_long(Fz, mu0_long, k_long)
    a = mu * (GRAVITY * math.cos(slope_angle) + downforce_force(ClA, v) / mass_kg)
    a += GRAVITY * math.sin(slope_angle)   # positive uphill helps braking
    return min(a, MAX_BRAKING_DECEL)

# ------------------------------------------------------------
# ACCELERATION (with slope)
# ------------------------------------------------------------
def engine_acceleration(v, power_kw, mass_kg, CdA, slope_angle=0.0):
    if v <= 0:
        return 3.0
    F_engine = power_kw * 1000.0 / v
    F_drag = 0.5 * AIR_DENSITY * CdA * v**2
    F_roll = ROLLING_RESISTANCE_COEFF * mass_kg * GRAVITY
    F_gravity = mass_kg * GRAVITY * math.sin(slope_angle)   # positive uphill
    net_force = F_engine - F_drag - F_roll - F_gravity
    a = net_force / mass_kg
    return min(a, 20.0)

# ------------------------------------------------------------
# STRAIGHT SIMULATION
# ------------------------------------------------------------
def simulate_straight(v0, length_m, target_speed, CdA, power_kw, mass_kg,
                      mu0_long, k_long, ClA, slope_angle=0.0):
    v = v0
    x = 0.0
    t = 0.0
    while x < length_m:
        remaining = length_m - x
        a_brake = braking_decel(mu0_long, k_long, ClA, v, slope_angle, mass_kg)

        if target_speed is not None and v > target_speed:
            braking_distance = (v**2 - target_speed**2) / (2.0 * a_brake)
            if remaining <= braking_distance:
                dt_needed = (v - target_speed) / a_brake
                t += dt_needed
                v = target_speed
                x = length_m
                break
            else:
                a = engine_acceleration(v, power_kw, mass_kg, CdA, slope_angle)
        else:
            a = engine_acceleration(v, power_kw, mass_kg, CdA, slope_angle)

        if target_speed is not None and a < 0 and v + a * DT < target_speed:
            a = (target_speed - v) / DT

        dx_full = v * DT + 0.5 * a * DT**2
        if x + dx_full >= length_m:
            a_quad = 0.5 * a
            b_quad = v
            c_quad = -remaining
            dt_needed = solve_quadratic(a_quad, b_quad, c_quad)
            if dt_needed is None:
                if v > 0:
                    dt_needed = remaining / v
                else:
                    dt_needed = 0.0
            t += dt_needed
            v = v + a * dt_needed
            if v < 0:
                v = 0
            x = length_m
            break
        else:
            x += dx_full
            v += a * DT
            if v < 0:
                v = 0
            t += DT

        if t > 120.0:
            break

    if x < length_m - 1e-3:
        remaining = length_m - x
        if v > 1.0:
            t += remaining / v
        else:
            t += remaining / 1.0
    return t, v

# ------------------------------------------------------------
# QUADRATIC SOLVER
# ------------------------------------------------------------
def solve_quadratic(a, b, c):
    if abs(a) < 1e-12:
        return -c / b if b != 0 else 0.0
    disc = b*b - 4*a*c
    if disc < 0:
        return None
    root1 = (-b + math.sqrt(disc)) / (2*a)
    root2 = (-b - math.sqrt(disc)) / (2*a)
    roots = [r for r in (root1, root2) if r > 0]
    return min(roots) if roots else None

# ------------------------------------------------------------
# FULL LAP SIMULATION
# ------------------------------------------------------------
def simulate_lap_time(segments, CdA, ClA, mu0_lat, k_lat, mu0_long, k_long,
                      power_kw=POWER_KW, mass_kg=MASS_KG,
                      alpha_peak_deg=6.0):
    """Simulate a full lap with the given physics parameters."""
    alpha_peak_rad = math.radians(alpha_peak_deg)
    v_max = max_speed(CdA, power_kw, mass_kg)
    v = 0.5 * v_max   # flying start

    total_time = 0.0
    for i, seg in enumerate(segments):
        # Slope angle from elevation_change_m if present
        if 'elevation_change_m' in seg:
            if seg['type'] == 'straight':
                seg_len = seg['length_m']
            else:
                seg_len = seg['radius_m'] * math.radians(seg['angle_deg'])
            slope_angle = math.atan2(seg['elevation_change_m'], seg_len)
        else:
            slope_angle = 0.0

        if seg['type'] == 'straight':
            target_speed = None
            if i+1 < len(segments) and segments[i+1]['type'] == 'corner':
                target_speed = corner_speed(segments[i+1]['radius_m'],
                                            mu0_lat, k_lat, ClA, mass_kg,
                                            slope_angle=slope_angle,
                                            alpha_peak_rad=alpha_peak_rad)
            t, v = simulate_straight(v, seg['length_m'], target_speed,
                                     CdA, power_kw, mass_kg,
                                     mu0_long, k_long, ClA, slope_angle)
            total_time += t
        else:  # corner
            v_corner = corner_speed(seg['radius_m'], mu0_lat, k_lat, ClA,
                                    mass_kg, slope_angle=slope_angle,
                                    alpha_peak_rad=alpha_peak_rad)
            arc_length = seg['radius_m'] * np.radians(seg['angle_deg'])
            t = arc_length / v_corner + FIXED_CORNER_PENALTY
            total_time += t
            v = v_corner
    return total_time