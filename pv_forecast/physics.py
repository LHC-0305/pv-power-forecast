"""Transparent physical PV model producing the reference target and night/post-processing masks.

IMPORTANT HONESTY BOUNDARY:
The bundled target ``reference_power_kw`` is computed by deterministic physical formulas
from public Open-Meteo reanalysis weather. It is a reproducible reference benchmark target,
NOT measured SCADA power from a specific power plant. Metrics reported on this target
characterize model performance on this public reproducible benchmark only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pv_forecast.config import PhysicsParams
from pv_forecast.solar import DEG, solar_position


def solar_geometry_and_poa(
    timestamps: pd.Series | pd.DatetimeIndex,
    ghi_wm2: np.ndarray,
    dni_wm2: np.ndarray,
    dhi_wm2: np.ndarray,
    phys: PhysicsParams,
) -> pd.DataFrame:
    """Compute solar geometry and south-tilted plane-of-array irradiance (Liu-Jordan isotropic sky).

    Open-Meteo hourly radiation timestamps denote the END of the preceding hour, so geometry
    uses interval midpoint ``hour - 0.5 h`` (verified against GHI identity DNI*sin(a)+DHI ~ GHI).
    Formulas (beta = tilt from horizontal, south-facing panel):
        cos(theta_i) = sin(decl)*sin(lat - beta) + cos(decl)*cos(lat - beta)*cos(hour_angle)
        beam_poa  = DNI * max(0, cos(theta_i))   if sun above horizon (sin_elev > 0), else 0
        diff_poa  = DHI * (1 + cos(beta)) / 2    if sun above horizon, else 0
        gnd_poa   = GHI * albedo * (1 - cos(beta))/2 if sun above horizon, else 0
        POA       = beam_poa + diff_poa + gnd_poa
    """
    pos = solar_position(timestamps, phys.latitude, phys.longitude)
    sin_elev = pos["sin_elev"].to_numpy(dtype=float)
    decl = pos["decl_rad"].to_numpy(dtype=float)
    ha = pos["hour_angle_rad"].to_numpy(dtype=float)
    lat = phys.latitude * DEG
    beta = phys.tilt_deg * DEG

    cos_inc = np.sin(decl) * np.sin(lat - beta) + np.cos(decl) * np.cos(lat - beta) * np.cos(ha)
    daytime = sin_elev > 0.0
    beam = np.where(daytime, np.maximum(dni_wm2, 0.0) * np.maximum(cos_inc, 0.0), 0.0)
    diffuse = np.where(daytime, np.maximum(dhi_wm2, 0.0) * (1.0 + np.cos(beta)) / 2.0, 0.0)
    ground = np.where(daytime, np.maximum(ghi_wm2, 0.0) * phys.albedo * (1.0 - np.cos(beta)) / 2.0, 0.0)
    poa = beam + diffuse + ground

    return pd.DataFrame(
        {
            "sin_elev": sin_elev,
            "solar_elev_deg": np.degrees(np.arcsin(np.clip(sin_elev, -1.0, 1.0))),
            "cos_inc_pos": np.where(daytime, np.maximum(cos_inc, 0.0), 0.0),
            "poa": poa,
            "beam_poa": beam,
            "diffuse_poa": diffuse,
            "ground_poa": ground,
        }
    )


def cell_temperature_c(temp_air_c: np.ndarray, poa_wm2: np.ndarray, noct_c: float = 45.0) -> np.ndarray:
    """Estimate cell temperature with classic NOCT formula: T_cell = T_air + (NOCT - 20)/800 * POA."""
    return np.asarray(temp_air_c, dtype=float) + (noct_c - 20.0) / 800.0 * np.asarray(poa_wm2, dtype=float)


def clean_physics_ac_power_kw(
    poa_wm2: np.ndarray,
    temp_air_c: np.ndarray,
    phys: PhysicsParams,
) -> np.ndarray:
    """Compute deterministic clean-physics hourly average AC power (kW) without random perturbation.

    Formula per kWp DC installed:
        T_cell   = T_air + (NOCT - 20)/800 * POA
        P_dc_rel = (POA / 1000) * max(0, 1 + gamma * (T_cell - 25)) * (1 - sys_loss_frac)
        P_ac_rel = min(P_dc_rel, inverter_ac_ratio)
    Note ``sys_loss_frac`` already includes inverter efficiency and all other system losses
    (do NOT multiply by an extra inverter efficiency factor again — avoid double counting).
    Night / sub-cutoff rule: if POA <= night_irradiance_cutoff_wm2, output is exactly 0 kW.
    """
    poa = np.asarray(poa_wm2, dtype=float)
    t_cell = cell_temperature_c(temp_air_c, poa, phys.noct_c)
    temp_factor = np.maximum(0.0, 1.0 + phys.gamma_per_c * (t_cell - 25.0))
    p_dc_rel = (poa / 1000.0) * temp_factor * (1.0 - phys.sys_loss_frac)
    p_ac_rel = np.minimum(p_dc_rel, phys.inverter_ac_ratio)
    on = poa > phys.night_irradiance_cutoff_wm2
    return np.where(on, np.maximum(p_ac_rel, 0.0), 0.0) * phys.capacity_kwp


def stationary_ar1_normal(n: int, phi: float, rng: np.random.Generator) -> np.ndarray:
    """Generate stationary N(0,1) AR(1) sequence: z_0 ~ N(0,1), z_t = phi*z_{t-1} + sqrt(1-phi^2)*eps_t."""
    if n <= 0:
        return np.empty(0, dtype=float)
    eps = rng.normal(0.0, np.sqrt(1.0 - phi * phi), size=n)
    z = np.empty(n, dtype=float)
    z[0] = rng.normal(0.0, 1.0)
    for t in range(1, n):
        z[t] = phi * z[t - 1] + eps[t]
    return z


def cloud_variability_shape(cloudcover_pct: np.ndarray) -> np.ndarray:
    """Dimensionless broken-cloud variability factor C*(100-C)/2500 in [0, 1], peaking at C=50%."""
    c = np.clip(np.asarray(cloudcover_pct, dtype=float), 0.0, 100.0)
    return c * (100.0 - c) / 2500.0


def reference_ac_power_series(
    poa_wm2: np.ndarray,
    temp_air_c: np.ndarray,
    cloudcover_pct: np.ndarray,
    phys: PhysicsParams,
) -> pd.DataFrame:
    """Compute reference target series: clean physics × cloud-transient × random derating (clipped).

    Perturbation layer (enabled by default, fixed seed, fully documented, NOT measured SCADA):
        sigma_C = cloud_transient_base_sigma * C*(100-C)/2500
        m_trans = max(0, 1 + sigma_C * z_t),  z_t stationary AR(1) normal (phi = ar1_phi)
        d_t     = Uniform(derate_min, derate_max) with probability derate_prob_daylight
                  during daytime (POA > cutoff), else 1.0
        P_ref   = clip(P_clean * m_trans * d_t, 0, capacity_ac_kw)
    When ``enable_operational_perturbation=False``, returns pure clean physics (for hand-checks).
    Returns DataFrame with ``ref_power_clean_kw``, ``ref_power_kw``, ``transient_factor``, ``derate_factor``.
    """
    poa = np.asarray(poa_wm2, dtype=float)
    p_clean = clean_physics_ac_power_kw(poa, temp_air_c, phys)
    n = len(poa)
    if not phys.enable_operational_perturbation:
        return pd.DataFrame(
            {
                "ref_power_clean_kw": p_clean,
                "ref_power_kw": p_clean,
                "transient_factor": np.ones(n, dtype=float),
                "derate_factor": np.ones(n, dtype=float),
            }
        )
    rng = np.random.default_rng(phys.perturbation_seed)
    z = stationary_ar1_normal(n, phys.ar1_phi, rng)
    sigma_c = phys.cloud_transient_base_sigma * cloud_variability_shape(cloudcover_pct)
    m_trans = np.maximum(0.0, 1.0 + sigma_c * z)
    daylight = poa > phys.night_irradiance_cutoff_wm2
    u_derate = rng.random(n)
    u_factor = rng.uniform(phys.derate_factor_min, phys.derate_factor_max, size=n)
    d_factor = np.where(daylight & (u_derate < phys.derate_prob_daylight), u_factor, 1.0)
    p_ref = np.clip(p_clean * m_trans * d_factor, 0.0, phys.ac_capacity_kw)
    return pd.DataFrame(
        {
            "ref_power_clean_kw": p_clean,
            "ref_power_kw": p_ref,
            "transient_factor": m_trans,
            "derate_factor": d_factor,
        }
    )


def night_mask_from_poa(poa_wm2: np.ndarray, phys: PhysicsParams) -> np.ndarray:
    """Boolean mask of night/no-light hours where POA <= night_irradiance_cutoff_wm2."""
    return np.asarray(poa_wm2, dtype=float) <= phys.night_irradiance_cutoff_wm2


def apply_physical_postprocess(
    pred_kw: np.ndarray,
    is_night: np.ndarray,
    capacity_ac_kw: float,
) -> np.ndarray:
    """Project raw predictions onto physical bounds: night->0, non-negative clip, AC cap clip.

    Night hours are always forced to 0 even if raw prediction is NaN (e.g. persistence lacks t-24h
    history). Daytime NaN predictions are preserved as NaN so metrics use pairwise-complete samples
    (and report exact n_samples); +Inf/-Inf predictions raise ValueError.
    Each finite coordinate is projected onto a box containing the true reference power, so on the
    reference target each finite hour's absolute error never increases (unit-tested elementwise).
    """
    p = np.asarray(pred_kw, dtype=float)
    if np.isinf(p).any():
        raise ValueError("预测序列含 Inf（模型输出异常无穷大），无法执行物理后处理。")
    night = np.asarray(is_night, dtype=bool)
    safe = np.where(np.isfinite(p), p, 0.0)
    out = np.where(night, 0.0, np.clip(safe, 0.0, capacity_ac_kw))
    out = np.where(np.isnan(p) & ~night, np.nan, out)
    return out
