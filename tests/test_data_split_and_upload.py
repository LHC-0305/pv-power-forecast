"""Data integrity, SHA-256 verification, leakage firewalls and CSV upload cleaning."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from pv_forecast.config import (
    DEFAULT_NWP_CSV,
    DEFAULT_PUBLIC_CSV,
    FC_FEATURES,
    FEATURE_COLUMNS,
    FEATURE_COLUMNS_NWP,
    FEATURE_MODE_NWP,
    FEATURE_MODE_POSTHOC,
    POSTHOC_EXTRA_FEATURES,
    ModelParams,
    PhysicsParams,
    feature_columns_for_mode,
)
from pv_forecast.data import (
    NWP_CORE_COLUMNS,
    load_nwp_forecast,
    load_public_weather,
    normalize_uploaded_weather,
    prepare_forecast_dataset,
    prepare_model_dataset,
    split_summary,
)


def test_public_weather_integrity_and_meta(weather_df, meta_dict):
    assert len(weather_df) == 26304
    assert meta_dict["rows"] == 26304
    assert meta_dict["latitude"] == 39.9 and meta_dict["longitude"] == 116.4
    assert "Open-Meteo" in meta_dict["attribution"]
    assert weather_df["timestamp"].iloc[0] == pd.Timestamp("2022-01-01 00:00:00")
    assert weather_df["timestamp"].iloc[-1] == pd.Timestamp("2024-12-31 23:00:00")
    assert weather_df.isna().sum().sum() == 0
    assert (weather_df["timestamp"] == pd.Timestamp("2024-02-29 12:00:00")).any()
    feb_2023 = (weather_df["timestamp"].dt.year == 2023) & (weather_df["timestamp"].dt.month == 2)
    feb_2024 = (weather_df["timestamp"].dt.year == 2024) & (weather_df["timestamp"].dt.month == 2)
    assert int(feb_2023.sum()) == 28 * 24
    assert int(feb_2024.sum()) == 29 * 24


def test_nwp_forecast_snapshot_integrity_and_meta(nwp_df, nwp_meta_dict):
    assert len(nwp_df) == 26304
    assert list(nwp_df.columns) == NWP_CORE_COLUMNS
    assert nwp_meta_dict["rows"] == 26304
    assert "CC BY 4.0" in nwp_meta_dict["license"]
    assert "previous_day1" in nwp_meta_dict["lead_time_convention"]
    assert nwp_df.isna().sum().sum() == 0
    # Physical sanity of NWP values: cloud cover 0–100, RH 0–100, nonnegative wind speed.
    assert nwp_df["cloudcover"].between(0, 100).all()
    assert nwp_df["relative_humidity_2m"].between(0, 100).all()
    assert (nwp_df["wind_speed_10m"] >= 0).all()


def test_nwp_tampered_csv_detected_by_sha256(tmp_path):
    src_meta = DEFAULT_NWP_CSV.with_suffix(".meta.json")
    dst_csv = tmp_path / DEFAULT_NWP_CSV.name
    shutil.copyfile(DEFAULT_NWP_CSV, dst_csv)
    shutil.copyfile(src_meta, tmp_path / src_meta.name)
    raw = dst_csv.read_bytes()
    # Flip one byte in file body without changing file size.
    dst_csv.write_bytes(raw[:200] + bytes([raw[200] ^ 1]) + raw[201:])
    with pytest.raises(ValueError, match="SHA-256"):
        load_nwp_forecast(dst_csv, verify_hash=True)


def test_era5_tampered_csv_detected_by_sha256(tmp_path):
    src_csv = DEFAULT_PUBLIC_CSV
    src_meta = src_csv.with_suffix(".meta.json")
    dst_csv = tmp_path / src_csv.name
    shutil.copyfile(src_csv, dst_csv)
    shutil.copyfile(src_meta, tmp_path / src_meta.name)
    raw = dst_csv.read_bytes()
    dst_csv.write_bytes(raw[:200] + bytes([raw[200] ^ 1]) + raw[201:])
    with pytest.raises(ValueError, match="SHA-256"):
        load_public_weather(dst_csv, verify_hash=True)


def test_day_ahead_feature_set_has_zero_observed_irradiance_leakage(dataset, weather_df, nwp_df, phys):
    """Scramble ALL realized irradiance & realized cloud: Mode A features must stay bit-identical,
    while reference target and Mode B features change."""
    assert set(FC_FEATURES).isdisjoint(set(POSTHOC_EXTRA_FEATURES))
    assert feature_columns_for_mode(FEATURE_MODE_NWP) == FC_FEATURES
    assert feature_columns_for_mode(FEATURE_MODE_POSTHOC) == FC_FEATURES + POSTHOC_EXTRA_FEATURES
    assert FEATURE_COLUMNS == FEATURE_COLUMNS_NWP
    with pytest.raises(ValueError, match="未知特征模式"):
        feature_columns_for_mode("invalid_mode")

    rng = np.random.default_rng(12345)
    era5_scrambled = weather_df.copy()
    era5_scrambled["shortwave_radiation"] = rng.uniform(0, 1000, size=len(era5_scrambled))
    era5_scrambled["direct_normal_irradiance"] = rng.uniform(0, 1000, size=len(era5_scrambled))
    era5_scrambled["diffuse_radiation"] = rng.uniform(0, 500, size=len(era5_scrambled))
    era5_scrambled["cloudcover"] = rng.uniform(0, 100, size=len(era5_scrambled))

    ds_scrambled = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_scrambled)
    # Mode A feature matrix is 100% invariant to changing future observed irradiance.
    np.testing.assert_array_equal(
        dataset[FEATURE_COLUMNS_NWP].to_numpy(dtype=float),
        ds_scrambled[FEATURE_COLUMNS_NWP].to_numpy(dtype=float),
    )
    # Night mask is pure astronomy -> also invariant!
    np.testing.assert_array_equal(dataset["is_night"].to_numpy(), ds_scrambled["is_night"].to_numpy())
    # Target power DOES change (proves target actually depends on realized weather, not on NWP inputs alone).
    assert not np.allclose(dataset["y_true_kw"].to_numpy(), ds_scrambled["y_true_kw"].to_numpy())


def test_strict_chronological_split_no_leakage(dataset, masks):
    train_m, val_m, test_m = masks["train"], masks["val"], masks["test"]
    assert int(train_m.sum()) == 14016
    assert int(val_m.sum()) == 3504
    assert int(test_m.sum()) == 8784
    assert int((train_m | val_m | test_m).sum()) == len(dataset)
    assert not ((train_m & val_m).any() or (train_m & test_m).any() or (val_m & test_m).any())

    t_train_max = dataset.loc[train_m, "timestamp"].max()
    t_val_min = dataset.loc[val_m, "timestamp"].min()
    t_val_max = dataset.loc[val_m, "timestamp"].max()
    t_test_min = dataset.loc[test_m, "timestamp"].min()
    t_test_max = dataset.loc[test_m, "timestamp"].max()
    assert t_train_max < t_val_min
    assert t_val_min - t_train_max == pd.Timedelta(hours=1)
    assert t_val_max < t_test_min
    assert t_test_min == pd.Timestamp("2024-01-01 00:00:00")
    assert t_test_max == pd.Timestamp("2024-12-31 23:00:00")

    summary = split_summary(dataset, masks)
    assert summary["样本小时数"].tolist() == [14016, 3504, 8784]


def test_persistence_uses_exact_past_24h_timestamp(dataset, masks):
    ds_ts = pd.Series(dataset["y_true_kw"].to_numpy(), index=dataset["timestamp"])
    idx = np.where(masks["test"])[0][[0, 1, 23, 24, 1000, 8783]]
    for i in idx:
        t = dataset.loc[i, "timestamp"]
        expected_lag = float(ds_ts.loc[t - pd.Timedelta(hours=24)])
        assert dataset.loc[i, "power_lag_24"] == pytest.approx(expected_lag)
        assert (t - pd.Timedelta(hours=24)) < t
    first_day_test = dataset.loc[masks["test"]].iloc[:24]
    assert first_day_test["power_lag_24"].notna().all()


def test_wind_unit_conversion_and_cyclical_encoding(nwp_df, phys):
    small = nwp_df.iloc[:72].copy()
    small.loc[0, "wind_speed_10m"] = 36.0
    ds = prepare_model_dataset(small, phys, power_kw=np.zeros(72))
    assert ds.loc[0, "fc_wind_ms"] == pytest.approx(10.0, rel=1e-12)
    assert np.allclose((ds["hour_sin"] ** 2 + ds["hour_cos"] ** 2).to_numpy(), 1.0, atol=1e-12)
    assert np.allclose((ds["doy_sin"] ** 2 + ds["doy_cos"] ** 2).to_numpy(), 1.0, atol=1e-12)


def test_normalize_uploaded_weather_only_no_irradiance_and_power_target():
    hours = pd.date_range("2024-03-01 00:00:00", periods=72, freq="h")
    raw = pd.DataFrame(
        {
            "时间": hours,
            "气温": np.linspace(0, 12, 72),
            "相对湿度": np.linspace(30, 80, 72),
            "预报风速": np.full(72, 4.0),  # km/h default
            "预报云量": np.linspace(0, 100, 72),
        }
    )
    clean, info = normalize_uploaded_weather(raw)
    assert info["has_power_kw"] is False
    assert info["has_full_irradiance"] is False
    ds_pred_only = prepare_model_dataset(clean, PhysicsParams())
    assert ds_pred_only["y_true_kw"].isna().all()
    assert not bool(ds_pred_only["is_reference_target"].iloc[0])
    # Weather-only rows still carry complete NWP/astronomical input features for direct inference.
    assert not ds_pred_only[FEATURE_COLUMNS_NWP].isna().any().any()


def test_normalize_uploaded_chinese_columns_ms_wind_and_power():
    hours = pd.date_range("2024-03-01 00:00:00", periods=48, freq="h")
    raw = pd.DataFrame(
        {
            "时间": hours,
            "气温": np.linspace(0, 12, 48),
            "相对湿度": np.linspace(30, 80, 48),
            "水平总辐照": np.linspace(0, 600, 48),
            "法向直射辐照": np.linspace(0, 700, 48),
            "散射辐照": np.linspace(0, 200, 48),
            "wind_ms": np.full(48, 5.0),  # 5 m/s = 18 km/h
            "云量": np.linspace(0, 100, 48),
            "实际功率": np.linspace(0, 50, 48),
        }
    )
    clean, info = normalize_uploaded_weather(raw)
    assert info["has_power_kw"] is True
    assert info["has_full_irradiance"] is True
    assert info["power_source_column"] == "实际功率"
    assert "m/s" in info["wind_unit_handling"]
    assert np.allclose(clean["wind_speed_10m"].to_numpy(), 18.0)
    ds = prepare_model_dataset(clean, PhysicsParams(), power_kw=clean["power_kw"].to_numpy())
    assert not bool(ds["is_reference_target"].iloc[0])
    assert np.allclose(ds["y_true_kw"].to_numpy(), raw["实际功率"].to_numpy())
    assert ds["y_true_kw"].between(0, 50).all()


def test_interpolate_short_gaps_exact_and_long_gaps_rejected():
    base_hours = pd.date_range("2024-03-01 00:00:00", periods=30, freq="h")
    temp = np.full(30, 10.0)
    temp[5] = 10.0
    temp[6] = np.nan
    temp[7] = np.nan
    temp[8] = 40.0  # two-hour gap between 10 and 40 -> exact 20, 30
    temp[20:24] = np.nan  # four-hour gap -> must NOT be bridged
    raw = pd.DataFrame(
        {
            "timestamp": base_hours,
            "temperature_2m": temp,
            "relative_humidity_2m": 50.0,
            "wind_speed_10m": 10.0,
            "cloudcover": 20.0,
        }
    )
    with pytest.raises(ValueError, match="缺失"):
        normalize_uploaded_weather(raw)

    raw_ok = raw.copy()
    raw_ok.loc[20:23, "temperature_2m"] = 15.0
    clean, info = normalize_uploaded_weather(raw_ok)
    assert info["interpolated_cells"] == 2
    assert clean.loc[6, "temperature_2m"] == pytest.approx(20.0)
    assert clean.loc[7, "temperature_2m"] == pytest.approx(30.0)


def test_upload_missing_columns_and_duplicates_handling():
    df = pd.DataFrame({"timestamp": ["2024-01-01 00:00:00"] * 3, "ghi": [1, 2, 3]})
    with pytest.raises(ValueError, match="缺少必需气象列"):
        normalize_uploaded_weather(df)

    hours = pd.date_range("2024-01-01 00:00:00", periods=10, freq="h")
    base = pd.DataFrame({c: 20.0 for c in NWP_CORE_COLUMNS if c != "timestamp"}, index=range(10))
    base["timestamp"] = hours
    base["temperature_2m"] = range(10)
    dup = pd.concat([base, base.iloc[[3]].assign(temperature_2m=999.0)], ignore_index=True)
    clean, info = normalize_uploaded_weather(dup)
    assert info["duplicates_removed"] == 1
    assert len(clean) == 10
    assert clean.loc[3, "temperature_2m"] == 999.0
    assert info["has_power_kw"] is False
    assert all(c in clean.columns for c in NWP_CORE_COLUMNS)


def test_model_params_validation():
    with pytest.raises(ValueError):
        ModelParams(ridge_alpha=-1)
    with pytest.raises(ValueError):
        ModelParams(rf_n_estimators=0)
    assert FEATURE_COLUMNS[0] == "fc_cloudcover"
