"""Physics hand-calculation, irradiance identity and mathematical post-processing tests."""

from __future__ import annotations

import numpy as np
import pytest

from pv_forecast.config import PhysicsParams
from pv_forecast.physics import (
    apply_physical_postprocess,
    clean_physics_ac_power_kw,
    cloud_variability_shape,
    reference_ac_power_series,
    stationary_ar1_normal,
)
from pv_forecast.solar import solar_position


def test_clean_physics_power_exact_handcalc():
    """At POA=800 W/m², T_air=20°C, NOCT=45: T_cell=45°C, factor=0.92, P_clean=100*0.8*0.92*0.86."""
    p = PhysicsParams(capacity_kwp=100.0, sys_loss_frac=0.14)
    poa = np.array([800.0, 800.0, 0.0])
    t_air = np.array([20.0, 45.0, 20.0])
    got = clean_physics_ac_power_kw(poa, t_air, p)
    # Point 0: T_cell = 20 + (45-20)/800*800 = 45; 1 - 0.004*(45-25) = 0.92 -> 100*0.8*0.92*0.86 = 63.296
    expected0 = 100.0 * 0.8 * 0.92 * 0.86
    # Point 1: T_cell = 45 + 25 = 70; temp factor = 1 - 0.004*45 = 0.82 -> 100*0.8*0.82*0.86 = 56.416
    expected1 = 100.0 * 0.8 * 0.82 * 0.86
    assert got[0] == pytest.approx(expected0, rel=1e-12)
    assert got[1] == pytest.approx(expected1, rel=1e-12)
    assert got[0] == pytest.approx(63.296, rel=1e-12)
    assert got[2] == 0.0


def test_clean_physics_inverter_cap_and_night_cutoff():
    """Sub-cutoff POA <= 5 W/m² must be exactly 0; inverter AC cap respected even in cold bright sun."""
    p = PhysicsParams(capacity_kwp=100.0, inverter_ac_ratio=1.0)
    poa = np.array([5.0, 4.9, 5.01])
    cold = np.array([-35.0, -35.0, -35.0])
    out = clean_physics_ac_power_kw(poa, cold, p)
    assert out[0] == 0.0
    assert out[1] == 0.0
    assert out[2] > 0.0

    p_cap = PhysicsParams(capacity_kwp=100.0, inverter_ac_ratio=0.8, sys_loss_frac=0.0)
    out_cap = clean_physics_ac_power_kw(np.array([1000.0]), np.array([-40.0]), p_cap)
    assert out_cap[0] == pytest.approx(80.0, rel=1e-12)
    assert p_cap.ac_capacity_kw == pytest.approx(80.0)


def test_perturbed_reference_bounds_night_and_reproducibility(phys):
    """Perturbed reference stays in [0, cap], is exactly 0 on night mask and repeats bit-identically."""
    rng = np.random.default_rng(7)
    poa = rng.uniform(0, 1200, size=5000)
    poa[::3] = 0.0
    t_air = rng.uniform(-15, 38, size=5000)
    cc = rng.uniform(0, 100, size=5000)
    s1 = reference_ac_power_series(poa, t_air, cc, phys)
    s2 = reference_ac_power_series(poa, t_air, cc, phys)
    assert np.array_equal(s1["ref_power_kw"].to_numpy(), s2["ref_power_kw"].to_numpy())
    assert np.all(s1["ref_power_kw"] >= 0.0)
    assert np.all(s1["ref_power_kw"] <= phys.ac_capacity_kw + 1e-12)
    assert np.all(s1.loc[poa <= phys.night_irradiance_cutoff_wm2, "ref_power_kw"] == 0.0)
    # Clean reference must also be 0 at night so dataset night mask and reference agree exactly.
    assert np.array_equal(s1["ref_power_clean_kw"].to_numpy() == 0.0, poa <= phys.night_irradiance_cutoff_wm2)
    # Derating only occurs on daylight hours with factors inside [min, max].
    d = s1["derate_factor"].to_numpy()
    changed = d < 1.0
    assert np.all(d[changed] >= phys.derate_factor_min - 1e-12)
    assert np.all(d[changed] <= phys.derate_factor_max + 1e-12)
    assert np.all(d[poa <= phys.night_irradiance_cutoff_wm2] == 1.0)


def test_cloud_shape_and_stationary_ar1_properties():
    assert cloud_variability_shape(np.array([0.0, 50.0, 100.0])).tolist() == [0.0, 1.0, 0.0]
    assert cloud_variability_shape(np.array([25.0, 75.0])).tolist() == pytest.approx([0.75, 0.75])
    rng = np.random.default_rng(123)
    z = stationary_ar1_normal(200_000, 0.9, rng)
    assert abs(float(np.mean(z))) < 0.03
    assert abs(float(np.std(z)) - 1.0) < 0.03
    assert abs(float(np.corrcoef(z[:-1], z[1:])[0, 1]) - 0.9) < 0.02


def test_postprocess_per_hour_absolute_error_never_increases(phys, dataset, masks):
    """On reference target, per-hour |error| after projection <= |error| before for arbitrary bad preds."""
    y_ref = dataset.loc[masks["test"], "ref_power_kw"].to_numpy()
    is_night = dataset.loc[masks["test"], "is_night"].to_numpy()
    rng = np.random.default_rng(99)
    for _trial in range(20):
        raw = y_ref + rng.normal(0, 40, size=len(y_ref)) + rng.choice([-1, 1], size=len(y_ref)) * 60
        post = apply_physical_postprocess(raw, is_night, phys.ac_capacity_kw)
        assert np.all(post >= 0.0) and np.all(post <= phys.ac_capacity_kw)
        assert np.all(post[is_night] == 0.0)
        assert np.all(np.abs(post - y_ref) <= np.abs(raw - y_ref) + 1e-9)


def test_open_meteo_hourly_radiation_time_identity(weather_df, phys):
    """Verify hour-0.5 interval midpoint convention on bundled Beijing data (GHI identity)."""
    ts = weather_df["timestamp"]
    pos = solar_position(ts, phys.latitude, phys.longitude)
    sin_elev = pos["sin_elev"].to_numpy()
    dni = weather_df["direct_normal_irradiance"].to_numpy()
    dhi = weather_df["diffuse_radiation"].to_numpy()
    ghi = weather_df["shortwave_radiation"].to_numpy()
    ghi_recon = np.where(sin_elev > 0, dni * np.maximum(sin_elev, 0.0) + dhi, 0.0)
    bright = ghi > 100.0
    mean_abs_err = float(np.mean(np.abs(ghi_recon[bright] - ghi[bright])))
    mean_rel_err = float(np.mean(np.abs(ghi_recon[bright] - ghi[bright]) / ghi[bright]))
    assert mean_abs_err < 3.0, f"DNI*sin(alpha)+DHI 与 GHI 平均绝对偏差过大: {mean_abs_err:.3f} W/m²"
    assert mean_rel_err < 0.01, f"GHI 恒等式平均相对误差过大: {mean_rel_err:.4%}"


def test_dataset_night_mask_matches_reference_zero(dataset, phys):
    night = dataset["is_night"].to_numpy()
    ref = dataset["ref_power_kw"].to_numpy()
    assert np.all(ref[night] == 0.0)
    assert np.all(dataset.loc[night, "poa_obs"].to_numpy() <= phys.night_irradiance_cutoff_wm2)
    # Solar geometry sanity: Beijing summer solstice noon elevation ~ 73° (90 - 40 + 23.4 ≈ 73.4°).
    ts_test = dataset["timestamp"]
    noon_mask = (ts_test.dt.strftime("%Y-%m-%d") == "2024-06-21") & (ts_test.dt.hour == 12)
    elev_noon = float(dataset.loc[noon_mask, "solar_elev_deg"].iloc[0])
    assert 65.0 < elev_noon < 76.0, f"夏至北京正午太阳高度异常: {elev_noon}"


def test_invalid_physics_params_raise():
    with pytest.raises(ValueError):
        PhysicsParams(capacity_kwp=0)
    with pytest.raises(ValueError):
        PhysicsParams(tilt_deg=120)
    with pytest.raises(ValueError):
        PhysicsParams(sys_loss_frac=1.2)


def test_topcon_gamma_optional_scenario_preserves_default():
    """TOPCon −0.29%/°C 仅作可选情景参数；默认 γ=−0.004（−0.40%/°C）严格不变。"""
    import pytest

    from pv_forecast.config import TOPCON_GAMMA_SCENARIO_PER_C, PhysicsParams, gamma_scenario_per_c

    assert PhysicsParams().gamma_per_c == pytest.approx(-0.004)
    assert gamma_scenario_per_c("default") == pytest.approx(-0.004)
    assert TOPCON_GAMMA_SCENARIO_PER_C == pytest.approx(-0.0029)
    assert gamma_scenario_per_c("topcon") == pytest.approx(-0.0029)
    with pytest.raises(ValueError):
        gamma_scenario_per_c("unknown")
