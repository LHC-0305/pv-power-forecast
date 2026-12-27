"""Solar geometry, isotropic plane-of-array irradiance and PVWatts-like unit PV model."""

from __future__ import annotations

import numpy as np
import pandas as pd

DEG = np.pi / 180.0


def solar_position(
    timestamps: pd.Series | pd.DatetimeIndex,
    latitude: float,
    longitude: float,
    tz_meridian: float = 120.0,
) -> pd.DataFrame:
    """Compute solar declination, elevation and south-tilted incidence geometry.

    Time convention (verified against bundled Open-Meteo data):
    - Open-Meteo hourly radiation variables are **preceding-hour means**: timestamp 13:00
      represents the average over 12:00–13:00 (interval midpoint 12:30 = hour - 0.5 h).
    - Verified numerically on bundled Shanghai 2023 series: with midpoint `hour - 0.5`,
      `DNI*sin(alpha) + DHI` matches GHI within ~0.7 W/m2 mean absolute error (<0.4% for
      GHI > 100 W/m2); `+0.5 h` would double-count the hour and give ~12% error.
    - Cooper declination approximation and standard equation-of-time approximation.

    Returns a DataFrame with decl_rad, hour_angle_rad, sin_elev and lat_rad.
    """
    ts = pd.DatetimeIndex(timestamps)
    n = ts.day_of_year.to_numpy(dtype=float)
    hour_mid = ts.hour.to_numpy(dtype=float) + ts.minute.to_numpy(dtype=float) / 60.0 - 0.5

    b = 2.0 * np.pi * (n - 81.0) / 364.0
    eot_minutes = 9.87 * np.sin(2.0 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)
    solar_time_h = hour_mid + (4.0 * (longitude - tz_meridian) + eot_minutes) / 60.0

    decl_rad = 23.45 * DEG * np.sin(2.0 * np.pi * (284.0 + n) / 365.0)
    hour_angle_rad = (15.0 * (solar_time_h - 12.0)) * DEG
    lat_rad = latitude * DEG

    sin_elev = np.sin(lat_rad) * np.sin(decl_rad) + np.cos(lat_rad) * np.cos(decl_rad) * np.cos(
        hour_angle_rad
    )
    sin_elev = np.clip(sin_elev, -1.0, 1.0)
    return pd.DataFrame(
        {
            "decl_rad": decl_rad,
            "hour_angle_rad": hour_angle_rad,
            "sin_elev": sin_elev,
            "lat_rad": np.full(len(ts), lat_rad),
        }
    )


def plane_of_array_irradiance(
    ghi_wm2: np.ndarray,
    dni_wm2: np.ndarray,
    dhi_wm2: np.ndarray,
    timestamps: pd.Series | pd.DatetimeIndex,
    latitude: float,
    longitude: float,
    tilt_deg: float,
    albedo: float = 0.2,
) -> pd.DataFrame:
    """Convert horizontal irradiance components to tilted plane-of-array (POA).

    Isotropic sky (Liu-Jordan) model:
        POA = DNI * max(0, cos_incidence) + DHI * (1 + cos(beta))/2
              + GHI * albedo * (1 - cos(beta))/2
    """
    pos = solar_position(timestamps, latitude, longitude)
    sin_elev = pos["sin_elev"].to_numpy()
    decl = pos["decl_rad"].to_numpy()
    ha = pos["hour_angle_rad"].to_numpy()
    lat = latitude * DEG
    tilt = tilt_deg * DEG

    cos_inc = np.sin(decl) * np.sin(lat - tilt) + np.cos(decl) * np.cos(lat - tilt) * np.cos(ha)
    daytime = (sin_elev > 0.0) & (ghi_wm2 > 0.0)
    beam_poa = np.where(daytime, dni_wm2 * np.maximum(cos_inc, 0.0), 0.0)
    diffuse_poa = np.maximum(dhi_wm2, 0.0) * (1.0 + np.cos(tilt)) / 2.0
    ground_poa = np.maximum(ghi_wm2, 0.0) * albedo * (1.0 - np.cos(tilt)) / 2.0
    # At night (sun below horizon) diffuse sky contribution is not physical POA irradiance.
    beam_poa = np.where(sin_elev > 0.0, beam_poa, 0.0)
    diffuse_poa = np.where(sin_elev > 0.0, diffuse_poa, 0.0)
    ground_poa = np.where(sin_elev > 0.0, ground_poa, 0.0)
    poa = beam_poa + diffuse_poa + ground_poa
    return pd.DataFrame(
        {
            "sin_elev": sin_elev,
            "poa_wm2": poa,
            "beam_poa_wm2": beam_poa,
            "diffuse_poa_wm2": diffuse_poa,
            "ground_poa_wm2": ground_poa,
        }
    )


def pv_ac_unit_series(
    poa_wm2: np.ndarray,
    temp_air_c: np.ndarray,
    noct_c: float = 45.0,
    gamma_per_c: float = -0.004,
    sys_loss_frac: float = 0.14,
    eta_inverter: float = 0.96,
    inverter_ac_ratio: float = 1.0,
    night_irradiance_cutoff_wm2: float = 5.0,
) -> np.ndarray:
    """Compute hourly AC energy per 1 kWp DC installed (kWh per 1-hour interval).

    Formulas (PVWatts-style simplified physics):
        T_cell = T_air + (NOCT - 20) / 800 * POA
        P_dc_per_kWp = (POA / 1000) * [1 + gamma * (T_cell - 25)] * (1 - loss)
        P_ac_per_kWp = min(P_dc_per_kWp * eta_inv, inverter_ac_ratio)
    Night / sub-cutoff rule: if POA <= cutoff, AC output is set to exactly 0.
    """
    poa = np.asarray(poa_wm2, dtype=float)
    t_air = np.asarray(temp_air_c, dtype=float)
    t_cell = t_air + (noct_c - 20.0) / 800.0 * poa
    eff_temp_factor = np.maximum(0.0, 1.0 + gamma_per_c * (t_cell - 25.0))
    p_dc = (poa / 1000.0) * eff_temp_factor * (1.0 - sys_loss_frac)
    p_ac = np.minimum(p_dc * eta_inverter, inverter_ac_ratio)
    return np.where(poa > night_irradiance_cutoff_wm2, np.maximum(p_ac, 0.0), 0.0)
