"""Tests for PVDAQ fetch/fuse rules and PVOD B-04 preprocessing + external validation honesty locks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.fetch_pvdaq_external import (
    PRECONFIGURED_SITES,
    check_peak_ratio_fuse,
)
from scripts.fetch_pvod_external import (
    PVOD_DEFAULT_ZIP_REL,
    PVOD_EXPECTED_MD5,
    PVOD_EXPECTED_SIZE_BYTES,
    PVOD_FTP_ENDPOINT,
    build_pvod_causal_feature_frame,
    compute_pvod_capacity_factor,
    convert_pvod_power_mw_to_kw,
    convert_pvod_utc_to_utc8,
    select_pvod_lmd_feature_columns,
    verify_pvod_zip_bytes,
)
from scripts.run_external_validation import (
    CAUSAL_FEATURE_COLUMNS,
    UPPER_BOUND_EXTRA_COLUMNS,
    build_pvdaq_model_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synth_hourly(
    ratios_by_year: list[float], cap_kw: float = 2.0, start_year: int = 2020
) -> pd.DataFrame:
    """Test-only synthetic hourly arrays to unit-test the mathematical fuse rule (not model data)."""
    base_ratio = min(min(ratios_by_year) * 0.8, 0.5)
    frames = []
    for yi, ratio in enumerate(ratios_by_year):
        yr = start_year + yi
        idx = pd.date_range(f"{yr}-01-01 00:00:00", f"{yr}-12-31 23:00:00", freq="h")
        base = np.ones(len(idx)) * (cap_kw * 1000.0 * base_ratio)
        # Set 20 top positions (> 0.1% quantile index ~9 points) to exact peak ratio * capacity W
        top_n = 20
        top_pos = np.linspace(0, len(idx) - 1, top_n, dtype=int)
        base[top_pos] = ratio * cap_kw * 1000.0
        frames.append(
            pd.DataFrame(
                {
                    "ac_power_w": base,
                    "poa_irradiance_w_m2": np.where(base > 50, 500.0, 10.0),
                    "ambient_temp_c": 20.0,
                },
                index=idx,
            )
        )
    return pd.concat(frames)


def test_pvdaq_fuse_rule_triggers_on_ratio_and_yoy_spike():
    """Unit-test fuse: in-range ratios pass; <0.3 ratio or >30% YoY change trips without unit repair."""
    ok_df = _make_synth_hourly([0.9, 0.91, 0.89, 0.92, 0.9])
    res_ok = check_peak_ratio_fuse(ok_df, 2.0)
    assert res_ok["passed"] is True and res_ok["tripped"] == []

    low_df = _make_synth_hourly([0.9, 0.9, 0.2])
    res_low = check_peak_ratio_fuse(low_df, 2.0)
    assert res_low["passed"] is False
    assert any(t["year"] == 2022 for t in res_low["tripped"])

    yoy_df = _make_synth_hourly([0.6, 0.6, 0.4])  # -33% YoY drop > 30% threshold
    res_yoy = check_peak_ratio_fuse(yoy_df, 2.0)
    assert res_yoy["passed"] is False and len(res_yoy["tripped"]) >= 1


def test_pvdaq_site_configs_and_no_unit_repair_hardcode():
    """Prechecked sites carry irradiance/temp sensors, kW capacity and 64-hex SHA-256; no /100 or /10000 repair."""
    import inspect

    import scripts.fetch_pvdaq_external as mod

    assert set(PRECONFIGURED_SITES) == {"33", "10"}
    for _key, cfg in PRECONFIGURED_SITES.items():
        assert cfg["nameplate_kw"] > 0
        assert cfg["ac_metric_id"] and cfg["irr_metric_id"] and cfg["temp_metric_id"]
        assert cfg["ac_units"] == "W" and cfg["irr_units"] == "W/m^2" and cfg["temp_units"] == "C"
        sha = cfg["expected_csv_sha256"]
        assert len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
        assert len(cfg["years"]) == 5
    src = inspect.getsource(mod.aggregate_hourly_from_frames)
    assert "/ 10000" not in src and "/ 100" not in src and "* 10000" not in src


def test_pvod_only_lmd_features_and_nwp_excluded():
    """B-04: lmd_* retained; nwp_* excluded due to unverified lead time."""
    df = pd.DataFrame(
        {
            "date_time": ["2021-01-01 00:00", "2021-01-01 00:15"],
            "nwp_globalirrad": [0.0, 100.0],
            "nwp_temper": [10.0, 11.0],
            "lmd_totalirrad": [1.0, 150.0],
            "lmd_ambienttemp": [9.0, 10.5],
            "power": [0.0, 0.1],
        }
    )
    cols = select_pvod_lmd_feature_columns(df)
    assert cols == ["lmd_ambienttemp", "lmd_totalirrad"]
    feats = build_pvod_causal_feature_frame(df)
    assert list(feats.columns) == cols
    assert all(not c.startswith("nwp_") for c in feats.columns)
    with pytest.raises(ValueError, match="lmd_"):
        select_pvod_lmd_feature_columns(df.drop(columns=["lmd_totalirrad", "lmd_ambienttemp"]))


def test_pvod_mw_to_kw_capacity_factor_1000():
    """B-04: station `power` is MW while metadata Capacity is kW (1000x difference)."""
    out = convert_pvod_power_mw_to_kw(np.array([0.5, 1.0, 2.5]))
    assert np.allclose(out, [500.0, 1000.0, 2500.0])
    cf = compute_pvod_capacity_factor(np.array([1.0]), 2000.0)
    assert np.allclose(cf, [0.5])
    # Mistaking MW for kW yields 0.0005 instead of 0.5 (1000x error) — lock test catches wrong factor
    assert not np.isclose(1.0 / 2000.0, cf[0])
    with pytest.raises(ValueError):
        compute_pvod_capacity_factor(np.array([1.0]), 0.0)


def test_pvod_utc_to_utc8_shift_and_cross_day():
    """B-04: UTC date_time shifted by +8 hours to Beijing local time (UTC+8), including day rollover."""
    got = convert_pvod_utc_to_utc8(["2021-06-01 00:00:00", "2021-06-01 16:30:00", "2021-12-31 16:00:00"])
    assert got.dt.strftime("%Y-%m-%d %H:%M:%S").tolist() == [
        "2021-06-01 08:00:00",
        "2021-06-02 00:30:00",
        "2022-01-01 00:00:00",
    ]


def test_pvod_zip_md5_gate_loud_failure_no_substitution(tmp_path: Path):
    """Blocked/missing or wrong-MD5 zip must fail loudly with guide, MD5 and placement path; never synthesize."""
    missing = tmp_path / "not_present.zip"
    with pytest.raises(FileNotFoundError) as exc_info:
        verify_pvod_zip_bytes(missing)
    msg = str(exc_info.value)
    assert PVOD_EXPECTED_MD5 in msg
    assert PVOD_FTP_ENDPOINT in msg
    assert PVOD_DEFAULT_ZIP_REL in msg
    assert "Please Login ScienceDB" in msg

    bad = tmp_path / PVOD_DEFAULT_ZIP_REL.split("/")[-1]
    bad.write_bytes(b"corrupted zip bytes")
    before_files = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(ValueError) as exc2:
        verify_pvod_zip_bytes(bad)
    assert PVOD_EXPECTED_MD5 in str(exc2.value)
    after_files = sorted(p.name for p in tmp_path.iterdir())
    assert before_files == after_files  # zero synthetic/substitute files generated


def test_external_main_causal_features_no_future_irradiance_leakage():
    """Main causal features must not change when future measured irradiance/temp are perturbed."""
    assert not (set(CAUSAL_FEATURE_COLUMNS) & set(UPPER_BOUND_EXTRA_COLUMNS))
    idx = pd.date_range("2022-03-01 00:00", periods=24 * 30, freq="h")
    t = np.arange(len(idx))
    irr = np.maximum(0.0, 600.0 * np.sin(np.pi * (idx.hour.to_numpy() - 6) / 12.0))
    pw = np.maximum(0.0, irr * 2.2 + 15.0 * np.sin(t * 0.3))
    tmp = 10.0 + 8.0 * np.sin(t / 24.0)
    hourly = pd.DataFrame({"ac_power_w": pw, "poa_irradiance_w_m2": irr, "ambient_temp_c": tmp}, index=idx)
    base = build_pvdaq_model_frame(hourly, 2.4)

    pert = hourly.copy()
    cut = idx[len(idx) // 2]
    fut_mask = pert.index > cut
    pert.loc[fut_mask, "poa_irradiance_w_m2"] = (
        hourly.loc[fut_mask, "poa_irradiance_w_m2"] * 0.5 + 30.0
    ).clip(lower=0.0, upper=1000.0)
    pert.loc[fut_mask, "ambient_temp_c"] = hourly.loc[fut_mask, "ambient_temp_c"] + 5.0
    pframe = build_pvdaq_model_frame(pert, 2.4)
    merged = base[base["timestamp"] <= cut].merge(
        pframe[pframe["timestamp"] <= cut], on="timestamp", suffixes=("_orig", "_pert")
    )
    assert len(merged) > 100
    for col in CAUSAL_FEATURE_COLUMNS:
        assert np.allclose(merged[f"{col}_orig"].to_numpy(), merged[f"{col}_pert"].to_numpy())
    # Oracle (future-hour) features DO change under future perturbation, proving perturbation took effect
    # For target timestamps after `cut`, oracle inputs at t+1 lie inside the perturbed window and MUST differ
    b_oracle = base.loc[base["timestamp"] > cut, "target_irr_oracle"].to_numpy()
    p_oracle = pframe.loc[pframe["timestamp"] > cut, "target_irr_oracle"].to_numpy()
    assert len(b_oracle) == len(p_oracle) and len(b_oracle) > 10
    assert not np.allclose(b_oracle, p_oracle)


def test_external_results_json_and_manifest_three_way_lock():
    """Result JSON (if present) and manifest external_validation entries obey used_in_model=false & no fake PVOD."""
    mf = json.loads((REPO_ROOT / "docs/data_sources.json").read_text(encoding="utf-8"))
    ext = [s for s in mf["sources"] if s.get("role") == "external_validation"]
    assert len(ext) == 2
    for s in ext:
        assert s["used_in_model"] is False
    by_id = {s["id"]: s for s in mf["sources"]}
    assert by_id["pvod_v1_scidb_external_validation"]["model_values"]["md5"] == PVOD_EXPECTED_MD5
    assert (
        by_id["pvod_v1_scidb_external_validation"]["model_values"]["size_bytes"] == PVOD_EXPECTED_SIZE_BYTES
    )

    rp = REPO_ROOT / "docs/external_validation_results.json"
    if rp.exists():
        doc = json.loads(rp.read_text(encoding="utf-8"))
        assert doc["datasets"]["pvod"]["status"] == "blocked"
        assert doc["datasets"]["pvod"]["metrics"] is None
        assert len(doc["datasets"]["pvdaq"]["stations"]) >= 1
        for st in doc["datasets"]["pvdaq"]["stations"].values():
            assert st["csv_sha256"] == st["expected_csv_sha256"]
            for m in st["main_causal_metrics"].values():
                assert 0.0 <= m["nrmse_pct"] < 100.0 and m["mae_kw"] > 0 and m["rmse_kw"] > 0
