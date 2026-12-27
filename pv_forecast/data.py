"""Data loading, SHA-256 integrity checks, feature engineering, causal splits and CSV upload cleaning.

Leakage firewall design:
- Day-ahead model inputs (``fc_*``) come ONLY from NWP 24h-ahead forecast variables and pure solar
  geometry / calendar encodings (both known before the forecast target hour).
- Reference target ``ref_power_kw`` is computed from ERA5 reanalysis (actual) irradiance via public
  PV physics plus fixed-seed plant perturbations, or replaced by uploaded measured ``power_kw``.
- Night mask for post-processing is ``solar_elevation_deg <= 0`` (pure astronomy, known ahead of time).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pv_forecast.config import DEFAULT_ERA5_CSV, DEFAULT_NWP_CSV, PhysicsParams
from pv_forecast.physics import reference_ac_power_series, solar_geometry_and_poa
from pv_forecast.solar import solar_position

ERA5_WEATHER_COLUMNS = [
    "timestamp",
    "temperature_2m",
    "relative_humidity_2m",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "wind_speed_10m",
    "cloudcover",
]
CANONICAL_WEATHER_COLUMNS = ERA5_WEATHER_COLUMNS  # backward-compatible alias

NWP_CORE_COLUMNS = [
    "timestamp",
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "cloudcover",
]

IRRADIANCE_COLUMNS = ["shortwave_radiation", "direct_normal_irradiance", "diffuse_radiation"]

COLUMN_ALIASES: dict[str, list[str]] = {
    "timestamp": ["timestamp", "time", "datetime", "date", "时间", "日期时间", "时间戳"],
    "temperature_2m": [
        "temperature_2m",
        "temperature",
        "temp",
        "temp_air",
        "t2m",
        "fc_temp_air",
        "气温",
        "温度",
        "环境温度",
        "预报气温",
    ],
    "relative_humidity_2m": [
        "relative_humidity_2m",
        "relative_humidity",
        "rh",
        "humidity",
        "fc_rh",
        "湿度",
        "相对湿度",
    ],
    "shortwave_radiation": [
        "shortwave_radiation",
        "ghi",
        "ghi_wm2",
        "swrad",
        "obs_ghi",
        "水平总辐照",
        "总辐照",
        "水平面总辐照度",
        "辐照度",
    ],
    "direct_normal_irradiance": [
        "direct_normal_irradiance",
        "dni",
        "dni_wm2",
        "obs_dni",
        "法向直射辐照",
        "法向直射辐照度",
        "直射辐照",
    ],
    "diffuse_radiation": [
        "diffuse_radiation",
        "dhi",
        "dhi_wm2",
        "obs_dhi",
        "散射辐照",
        "水平散射辐照度",
        "散射辐射",
    ],
    "wind_speed_10m": [
        "wind_speed_10m",
        "wind_speed",
        "wind",
        "wspd",
        "fc_wind",
        "风速",
        "风速kmh",
        "10m风速",
        "预报风速",
    ],
    "cloudcover": ["cloudcover", "cloud_cover", "cloud", "cc", "fc_cloudcover", "云量", "总云量", "预报云量"],
}
WIND_MS_ALIASES = {"wind_speed_ms", "wind_ms", "ws_ms", "fc_wind_ms", "风速ms", "风速(m/s)", "风速（m/s）"}
POWER_ALIASES = [
    "power_kw",
    "power",
    "p_ac",
    "ac_power",
    "power_ac",
    "active_power",
    "y_true_kw",
    "功率",
    "功率kw",
    "有功功率",
    "实际功率",
    "实测功率",
    "功率（kw）",
]

TARGET_PROVENANCE_REFERENCE = "ERA5实际气象驱动参考功率（非实测SCADA）"
TARGET_PROVENANCE_EXTERNAL = "上传文件自带功率列（来源由用户保证）"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_verified_snapshot(
    path: Path,
    required_columns: list[str],
    verify_hash: bool,
) -> tuple[pd.DataFrame, dict]:
    """Common strict validator for bundled public CSV snapshots (SHA-256, hourly continuity, NaN)."""
    if not path.exists():
        raise FileNotFoundError(f"未找到公开数据文件：{path}")
    meta_path = path.with_suffix(".meta.json")
    meta: dict = {}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        expected_sha = meta.get("csv_sha256")
        if verify_hash and expected_sha:
            actual_sha = sha256_file(path)
            if actual_sha.lower() != str(expected_sha).lower():
                raise ValueError(f"数据文件 SHA-256 校验不一致：期望 {expected_sha}，实际 {actual_sha}")

    df = pd.read_csv(path)
    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"数据文件缺少必需列：{missing_cols}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    df = df.sort_values("timestamp").reset_index(drop=True)

    expected_rows = int(meta.get("rows", 26304)) if meta else 26304
    if len(df) != expected_rows:
        raise ValueError(f"数据行数应为 {expected_rows}，实际 {len(df)}。")
    diffs = df["timestamp"].diff().dropna()
    if not (diffs == pd.Timedelta(hours=1)).all():
        raise ValueError("时间戳不是严格连续整点（存在缺时或重复时间戳）。")
    num_cols = [c for c in required_columns if c != "timestamp"]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if df[num_cols].isna().any().any():
        raise ValueError("数值气象列含缺失值 NaN。")
    return df[required_columns].copy(), meta


def load_public_weather(
    csv_path: str | Path | None = None,
    verify_hash: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load bundled Open-Meteo ERA5 realized weather snapshot (drives reference power target)."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_ERA5_CSV
    df, meta = _load_verified_snapshot(path, ERA5_WEATHER_COLUMNS, verify_hash)
    if (df["shortwave_radiation"] < 0).any():
        raise ValueError("ERA5 水平总辐照 GHI 出现负值。")
    return df, meta


def load_nwp_forecast(
    csv_path: str | Path | None = None,
    verify_hash: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Load bundled Open-Meteo Previous-Runs JMA GSM 24h-ahead NWP forecast snapshot.

    Contains day-ahead forecast temperature, relative humidity, wind speed and total cloud cover
    (radiation sub-variables for JMA are not archived and were NOT synthesized — see meta JSON).
    """
    path = Path(csv_path) if csv_path is not None else DEFAULT_NWP_CSV
    return _load_verified_snapshot(path, NWP_CORE_COLUMNS, verify_hash)


def _add_time_and_solar_features(df: pd.DataFrame, phys: PhysicsParams) -> None:
    """In-place add pure astronomical geometry and interval-midpoint cyclical time features."""
    ts_dt = pd.DatetimeIndex(df["timestamp"])
    pos = solar_position(ts_dt, phys.latitude, phys.longitude)
    sin_elev = pos["sin_elev"].to_numpy(dtype=float)
    decl = pos["decl_rad"].to_numpy(dtype=float)
    ha = pos["hour_angle_rad"].to_numpy(dtype=float)
    lat = np.deg2rad(phys.latitude)
    beta = np.deg2rad(phys.tilt_deg)
    cos_inc = np.sin(decl) * np.sin(lat - beta) + np.cos(decl) * np.cos(lat - beta) * np.cos(ha)

    df["sin_elev"] = sin_elev
    df["solar_elev_deg"] = np.degrees(np.arcsin(np.clip(sin_elev, -1.0, 1.0)))
    df["cos_inc_pos"] = np.where(sin_elev > 0.0, np.maximum(cos_inc, 0.0), 0.0)

    # Open-Meteo hourly timestamps mark interval end -> midpoint phase hour - 0.5 wrapped into [0, 24).
    hour_mid_phase = (
        ts_dt.hour.to_numpy(dtype=float) + ts_dt.minute.to_numpy(dtype=float) / 60.0 - 0.5
    ) % 24.0
    doy = ts_dt.day_of_year.to_numpy(dtype=float)
    df["hour_sin"] = np.sin(2.0 * np.pi * hour_mid_phase / 24.0)
    df["hour_cos"] = np.cos(2.0 * np.pi * hour_mid_phase / 24.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * (doy - 1.0) / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * (doy - 1.0) / 365.25)


def prepare_forecast_dataset(
    nwp_weather: pd.DataFrame,
    phys: PhysicsParams,
    obs_weather: pd.DataFrame | None = None,
    power_kw: np.ndarray | None = None,
) -> pd.DataFrame:
    """Assemble model-ready dataset with strict separation of forecast inputs and target drivers.

    Parameters:
        nwp_weather: Forecast weather table with NWP_CORE_COLUMNS (plus optional irradiance columns).
            In default public benchmark this is JMA GSM 24h-ahead NWP forecast.
        phys: Physical parameters of reference PV plant.
        obs_weather: Optional ERA5 realized weather table (same timestamps) driving reference target
            and post-hoc teaching features ``obs_*`` / ``poa_obs``. If None, irradiance columns from
            ``nwp_weather`` itself are used (single-table upload mode, recorded in metadata).
        power_kw: Optional external measured power series replacing reference target as ``y_true_kw``.
    """
    missing_nwp = [c for c in NWP_CORE_COLUMNS if c not in nwp_weather.columns]
    if missing_nwp:
        raise ValueError(f"预测气象输入缺少必需列：{missing_nwp}")

    nw = nwp_weather.copy()
    nw["timestamp"] = pd.to_datetime(nw["timestamp"], errors="raise")
    nw = nw.sort_values("timestamp").reset_index(drop=True)
    if nw["timestamp"].duplicated().any():
        raise ValueError("预测气象输入存在重复时间戳，请先使用 normalize_uploaded_weather 清洗去重。")
    if len(nw) == 0:
        raise ValueError("预测气象输入为空。")

    has_own_irr = all(c in nw.columns for c in IRRADIANCE_COLUMNS)
    if obs_weather is None:
        obs_aligned = None
        if has_own_irr:
            obs_src = nw
        else:
            obs_src = None
    else:
        missing_obs = [c for c in ERA5_WEATHER_COLUMNS if c not in obs_weather.columns]
        if missing_obs:
            raise ValueError(f"ERA5 实际气象缺少必需列：{missing_obs}")
        ow = obs_weather.copy()
        ow["timestamp"] = pd.to_datetime(ow["timestamp"], errors="raise")
        ow = ow.sort_values("timestamp").reset_index(drop=True)
        merged_ts = pd.merge(nw[["timestamp"]], ow[["timestamp"]], on="timestamp", how="left", indicator=True)
        if (merged_ts["_merge"] != "both").any():
            raise ValueError("NWP 预测气象与 ERA5 实际气象时间戳集合不一致，无法逐时对齐。")
        obs_aligned = (
            nw[["timestamp"]].merge(ow, on="timestamp", how="left", sort=False).reset_index(drop=True)
        )
        obs_src = obs_aligned

    df = nw[NWP_CORE_COLUMNS].copy()
    # Day-ahead forecast input features (fc_*): NEVER include observed irradiance.
    df["fc_cloudcover"] = pd.to_numeric(nw["cloudcover"], errors="raise").to_numpy(dtype=float)
    df["fc_temp_air"] = pd.to_numeric(nw["temperature_2m"], errors="raise").to_numpy(dtype=float)
    df["fc_rh"] = pd.to_numeric(nw["relative_humidity_2m"], errors="raise").to_numpy(dtype=float)
    df["fc_wind_ms"] = pd.to_numeric(nw["wind_speed_10m"], errors="raise").to_numpy(dtype=float) / 3.6

    _add_time_and_solar_features(df, phys)

    # Reference target driver: ERA5 realized irradiance (or uploaded irradiance if obs_weather omitted).
    if obs_src is not None:
        poa_df = solar_geometry_and_poa(
            df["timestamp"],
            obs_src["shortwave_radiation"].to_numpy(dtype=float),
            obs_src["direct_normal_irradiance"].to_numpy(dtype=float),
            obs_src["diffuse_radiation"].to_numpy(dtype=float),
            phys,
        )
        for col in ("poa", "beam_poa", "diffuse_poa", "ground_poa"):
            df[col if col != "poa" else "poa_obs"] = poa_df[col].to_numpy(dtype=float)
        df["obs_ghi"] = obs_src["shortwave_radiation"].to_numpy(dtype=float)
        df["obs_dni"] = obs_src["direct_normal_irradiance"].to_numpy(dtype=float)
        df["obs_dhi"] = obs_src["diffuse_radiation"].to_numpy(dtype=float)
        df["obs_cloudcover"] = obs_src["cloudcover"].to_numpy(dtype=float)
        ref_df = reference_ac_power_series(
            df["poa_obs"].to_numpy(dtype=float),
            obs_src["temperature_2m"].to_numpy(dtype=float),
            df["obs_cloudcover"].to_numpy(dtype=float),
            phys,
        )
        for col in ref_df.columns:
            df[col] = ref_df[col].to_numpy(dtype=float)
    else:
        for col in (
            "poa_obs",
            "beam_poa",
            "diffuse_poa",
            "ground_poa",
            "obs_ghi",
            "obs_dni",
            "obs_dhi",
            "obs_cloudcover",
        ):
            df[col] = np.nan
        for col in ("ref_power_clean_kw", "ref_power_kw", "transient_factor", "derate_factor"):
            df[col] = np.nan

    if power_kw is not None:
        ext = np.asarray(power_kw, dtype=float)
        if ext.shape != (len(df),):
            raise ValueError(f"外部功率长度 {ext.shape} 与数据长度 {len(df)} 不一致。")
        df["y_true_kw"] = ext
        df["is_reference_target"] = False
        df["target_provenance"] = TARGET_PROVENANCE_EXTERNAL
    else:
        if obs_src is None:
            # Pure forecast-only inference on weather CSV with neither power labels nor irradiance:
            # allow dataset construction so callers can run prediction-only without fabricating y_true.
            df["y_true_kw"] = np.full(len(df), np.nan, dtype=float)
            df["is_reference_target"] = False
            df["target_provenance"] = "未提供目标真值（仅预测输出模式）"
        else:
            df["y_true_kw"] = df["ref_power_kw"].to_numpy(dtype=float)
            df["is_reference_target"] = True
            df["target_provenance"] = TARGET_PROVENANCE_REFERENCE

    # Astronomical night mask (sun below horizon): known ahead of time, zero weather leakage.
    # Note solar_geometry_and_poa sets POA=0 whenever sin_elev<=0, so ref_power[is_night] == 0 exactly.
    df["is_night"] = df["sin_elev"].to_numpy(dtype=float) <= 0.0

    # Causal persistence input: exact t - 24h target power lookup (strictly past information only).
    ts_dt = pd.DatetimeIndex(df["timestamp"])
    s_power = pd.Series(df["y_true_kw"].to_numpy(dtype=float), index=ts_dt)
    lag_index = ts_dt - pd.Timedelta(hours=24)
    df["power_lag_24"] = s_power.reindex(lag_index).to_numpy(dtype=float)
    return df


def prepare_model_dataset(
    weather: pd.DataFrame,
    phys: PhysicsParams,
    power_kw: np.ndarray | None = None,
    obs_weather: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compatibility wrapper: single weather table supplies forecast inputs (and irradiance target driver)."""
    return prepare_forecast_dataset(weather, phys, obs_weather=obs_weather, power_kw=power_kw)


def split_time_series(dataset: pd.DataFrame, train_ratio: float = 0.8) -> dict[str, np.ndarray]:
    """Chronological non-overlapping split: pre-2024 pool (train/val) + full year 2024 test.

    For bundled 2022–2024 dataset:
    - Pool 2022-01-01 ~ 2023-12-31 = 17,520 h -> 80% train = 14,016 h, 20% validation = 3,504 h.
    - Independent test = entire 2024 leap year = 8,784 h (covers all 4 seasons + Feb 29).
    Asserts strict temporal ordering so no future information leaks into train/val/test.
    """
    if not 0.5 <= train_ratio <= 0.95:
        raise ValueError("训练集占历史池比例须在 [0.5, 0.95] 之间。")
    ts = pd.DatetimeIndex(dataset["timestamp"])
    if not ts.is_monotonic_increasing:
        raise ValueError("数据集时间戳必须已按时间升序排列。")
    pool_idx = np.where(ts < pd.Timestamp("2024-01-01"))[0]
    test_idx = np.where(ts >= pd.Timestamp("2024-01-01"))[0]
    if len(pool_idx) < 1000 or len(test_idx) < 100:
        raise ValueError("时间跨度不足：要求 2024 年之前有足够历史样本且 2024 年测试集非空。")

    n_train = int(len(pool_idx) * train_ratio)
    train_idx = pool_idx[:n_train]
    val_idx = pool_idx[n_train:]

    train_mask = np.zeros(len(dataset), dtype=bool)
    val_mask = np.zeros(len(dataset), dtype=bool)
    test_mask = np.zeros(len(dataset), dtype=bool)
    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    assert dataset.loc[train_mask, "timestamp"].max() < dataset.loc[val_mask, "timestamp"].min()
    assert dataset.loc[val_mask, "timestamp"].max() < dataset.loc[test_mask, "timestamp"].min()
    return {"train": train_mask, "val": val_mask, "test": test_mask}


def split_uploaded_chronological(dataset: pd.DataFrame, train_ratio: float = 0.8) -> dict[str, np.ndarray]:
    """Chronological 3-way split for arbitrary uploaded CSV without fixed 2024 calendar assumptions.

    Layout: first ``train_ratio`` rows -> train; next half of remaining -> validation; final 20%
    (when train_ratio=0.8) -> independent test. Minimum total length is 360 h (15 days) so that
    train, validation and test each contain meaningful diurnal cycles and sufficient samples.
    """
    n = len(dataset)
    if n < 360:
        raise ValueError(
            f"上传数据共 {n} 小时，重训评估至少需要 360 小时（15 天）；更少数据请用“直接预测”模式。"
        )
    if not 0.5 <= train_ratio <= 0.9:
        raise ValueError("训练集比例须在 [0.5, 0.9] 之间。")
    n_train = int(n * train_ratio)
    n_val = int((n - n_train) // 2)
    if n_train < 100 or n_val < 48 or (n - n_train - n_val) < 48:
        raise ValueError("切分后训练/验证/测试子集样本不足（各需 ≥48 小时且训练 ≥100 小时）。")
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    train_mask[:n_train] = True
    val_mask[n_train : n_train + n_val] = True
    test_mask[n_train + n_val :] = True
    ts = pd.DatetimeIndex(dataset["timestamp"])
    assert ts[train_mask].max() < ts[val_mask].min() < ts[test_mask].min()
    return {"train": train_mask, "val": val_mask, "test": test_mask}


def split_summary(dataset: pd.DataFrame, masks: dict[str, np.ndarray]) -> pd.DataFrame:
    """Summarize sample counts and time ranges for train/val/test splits."""
    rows = []
    labels = {
        "train": "训练集（拟合模型参数）",
        "val": "验证集（历史池后20%）",
        "test": "独立测试集（2024全年）",
    }
    for key, label in labels.items():
        sub = dataset.loc[masks[key]]
        rows.append(
            {
                "数据集": label,
                "代码": key,
                "样本小时数": int(len(sub)),
                "起始时间": sub["timestamp"].min().strftime("%Y-%m-%d %H:%M"),
                "结束时间": sub["timestamp"].max().strftime("%Y-%m-%d %H:%M"),
                "平均目标功率_kW": round(float(sub["y_true_kw"].mean()), 3),
            }
        )
    return pd.DataFrame(rows)


def build_upload_template_df(
    nwp_weather: pd.DataFrame,
    era5_weather: pd.DataFrame,
    phys: PhysicsParams,
    start_date: str = "2024-06-01",
    hours: int = 720,
) -> pd.DataFrame:
    """Build deterministic example CSV template for upload demos (labeled demonstration slice).

    Weather forecast inputs (cloud/temp/RH/wind) come from JMA GSM 24h-ahead forecast; irradiance
    GHI/DNI/DHI and the demonstration ``power_kw`` target come from ERA5-driven reference physics.
    Default 720 h (exact full month June 2024 = 30 days × 24 h) satisfies both direct-prediction
    and retraining split (>=360 h).
    """
    ds = prepare_forecast_dataset(nwp_weather, phys, obs_weather=era5_weather)
    t0 = pd.Timestamp(f"{start_date} 00:00:00")
    t1 = t0 + pd.Timedelta(hours=hours)
    sub = ds.loc[(ds["timestamp"] >= t0) & (ds["timestamp"] < t1)].copy()
    if len(sub) != hours:
        raise ValueError(
            f"公开数据在 {start_date} 起的 {hours} 小时范围内不足 {hours} 行（实际 {len(sub)}）。"
        )
    return pd.DataFrame(
        {
            "timestamp": sub["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "temperature_2m": sub["temperature_2m"],
            "relative_humidity_2m": sub["relative_humidity_2m"],
            "wind_speed_10m": sub["wind_speed_10m"],
            "cloudcover": sub["cloudcover"],
            "shortwave_radiation": sub["obs_ghi"].round(1),
            "direct_normal_irradiance": sub["obs_dni"].round(1),
            "diffuse_radiation": sub["obs_dhi"].round(1),
            "power_kw": sub["y_true_kw"],
        }
    )


def _interpolate_short_gaps(series: pd.Series, max_run: int = 3) -> tuple[pd.Series, int]:
    """Linearly interpolate interior NaN runs of length <= max_run without bridging longer gaps.

    Avoids pandas interpolate(limit=N) semantics that bridge up to 2N consecutive NaNs.
    Returns ``(filled_series, interpolated_cell_count)``; leading/trailing NaNs are not filled.
    """
    values = series.to_numpy(dtype=float)
    is_na = np.isnan(values)
    if not is_na.any():
        return series.astype(float).copy(), 0
    filled = values.copy()
    n = len(values)
    interpolated = 0
    i = 0
    while i < n:
        if not is_na[i]:
            i += 1
            continue
        j = i
        while j < n and is_na[j]:
            j += 1
        run_len = j - i
        has_left = i > 0 and not is_na[i - 1]
        has_right = j < n and not is_na[j]
        if has_left and has_right and run_len <= max_run:
            left_val = values[i - 1]
            right_val = values[j]
            for k in range(i, j):
                frac = (k - (i - 1)) / (run_len + 1)
                filled[k] = left_val + frac * (right_val - left_val)
            interpolated += run_len
        i = j
    return pd.Series(filled, index=series.index, dtype=float), interpolated


def normalize_uploaded_weather(
    raw_df: pd.DataFrame,
    power_col_override: str | None = None,
    require_irradiance: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Map uploaded CSV columns (English/Chinese aliases) to canonical schema and clean data.

    Core required fields (in English alias or Chinese): timestamp, temperature, humidity, wind speed,
    cloud cover. Irradiance GHI/DNI/DHI are optional by default (day-ahead mode only needs cloud/temp/
    humidity/wind + solar geometry); required when ``require_irradiance=True`` or when reference target
    is requested without a ``power_kw`` column. Power column (``power_kw``/``实际功率`` etc.) is optional.
    """
    if raw_df is None or len(raw_df) == 0:
        raise ValueError("上传的 CSV 为空或没有数据行。")
    lower_map: dict[str, str] = {}
    for orig_col in raw_df.columns:
        key = str(orig_col).strip().lower()
        if key not in lower_map:
            lower_map[key] = orig_col

    used_sources: dict[str, str] = {}

    def find_col(canonical: str) -> str | None:
        for alias in COLUMN_ALIASES[canonical]:
            if alias in lower_map and lower_map[alias] not in used_sources.values():
                return lower_map[alias]
        return None

    rename: dict[str, str] = {}
    for canonical in NWP_CORE_COLUMNS:
        found = find_col(canonical)
        if found is None:
            continue
        rename[found] = canonical
        used_sources[canonical] = found

    wind_unit_note = "km/h（按默认风速单位处理）"
    wind_scale = 1.0
    if "wind_speed_10m" not in rename.values():
        for orig_col in raw_df.columns:
            if str(orig_col).strip().lower() in WIND_MS_ALIASES:
                rename[orig_col] = "wind_speed_10m"
                wind_scale = 3.6
                wind_unit_note = "m/s（识别自列名，已 ×3.6 转换为 km/h 标准列）"
                break

    missing_core = [c for c in NWP_CORE_COLUMNS if c not in rename.values()]
    if missing_core:
        raise ValueError(
            f"上传 CSV 缺少必需气象列（映射后）：{missing_core}。"
            "必需项：时间、气温、相对湿度、风速、云量；辐照 GHI/DNI/DHI 与功率 power_kw 可选。"
        )

    irr_present: list[str] = []
    for canonical in IRRADIANCE_COLUMNS:
        found = find_col(canonical)
        if found is not None:
            rename[found] = canonical
            used_sources[canonical] = found
            irr_present.append(canonical)

    has_full_irr = len(irr_present) == 3
    has_partial_irr = 0 < len(irr_present) < 3
    if require_irradiance and not has_full_irr:
        raise ValueError("当前操作要求完整辐照列（GHI、DNI、DHI 三项），上传文件未提供完整三项。")

    keep_cols = list(NWP_CORE_COLUMNS) + [c for c in IRRADIANCE_COLUMNS if c in irr_present]
    out = raw_df.rename(columns=rename)[keep_cols].copy()

    power_src_col = None
    if power_col_override:
        if power_col_override not in raw_df.columns:
            raise ValueError(f"指定的功率列 {power_col_override} 不在上传文件中。")
        power_src_col = power_col_override
    else:
        for orig_col in raw_df.columns:
            if str(orig_col).strip().lower() in POWER_ALIASES and orig_col not in rename:
                power_src_col = orig_col
                break
    has_power = power_src_col is not None
    if has_power:
        out["power_kw"] = pd.to_numeric(raw_df[power_src_col], errors="coerce")

    ts_parsed = pd.to_datetime(out["timestamp"], errors="coerce")
    bad_ts_count = int(ts_parsed.isna().sum())
    out["timestamp"] = ts_parsed
    out = out.dropna(subset=["timestamp"]).sort_values("timestamp")
    before_dedup = len(out)
    out = out.drop_duplicates(subset=["timestamp"], keep="last").reset_index(drop=True)
    duplicates_removed = before_dedup - len(out)

    total_interp = 0
    for col in keep_cols:
        if col == "timestamp":
            continue
        numeric_s = pd.to_numeric(out[col], errors="coerce").astype(float)
        if col == "wind_speed_10m" and wind_scale != 1.0:
            numeric_s = numeric_s * wind_scale
        filled, cnt = _interpolate_short_gaps(numeric_s, max_run=3)
        out[col] = filled.to_numpy(dtype=float)
        total_interp += cnt
    if has_power:
        p_num = pd.to_numeric(out["power_kw"], errors="coerce").astype(float)
        out["power_kw"] = p_num.to_numpy(dtype=float)

    remaining_na = int(out[[c for c in keep_cols if c != "timestamp"]].isna().sum().sum())
    if remaining_na > 0:
        raise ValueError(
            f"上传数据插值后仍剩余 {remaining_na} 个气象缺失单元格（仅自动填补连续 ≤3 小时的内部缺口，"
            "首尾缺失与长缺口需先在源数据中补齐）。"
        )
    if has_full_irr and (out[IRRADIANCE_COLUMNS] < -1e-6).any().any():
        raise ValueError("辐照度列存在明显负值（<0），请检查上传单位与数据质量。")
    rh_clipped = int(((out["relative_humidity_2m"] < 0) | (out["relative_humidity_2m"] > 100)).sum())
    cc_clipped = int(((out["cloudcover"] < 0) | (out["cloudcover"] > 100)).sum())
    out["relative_humidity_2m"] = out["relative_humidity_2m"].clip(0.0, 100.0)
    out["cloudcover"] = out["cloudcover"].clip(0.0, 100.0)
    if has_power and int(out["power_kw"].isna().sum()) > 0:
        out = out.dropna(subset=["power_kw"]).reset_index(drop=True)

    diffs = out["timestamp"].diff().dropna()
    non_hourly_steps = int((diffs != pd.Timedelta(hours=1)).sum())
    info = {
        "rows": int(len(out)),
        "duplicates_removed": int(duplicates_removed),
        "bad_timestamps_removed": int(bad_ts_count),
        "interpolated_cells": int(total_interp),
        "rh_clipped_cells": int(rh_clipped),
        "cloudcover_clipped_cells": int(cc_clipped),
        "non_hourly_gaps": int(non_hourly_steps),
        "wind_unit_handling": wind_unit_note,
        "has_power_kw": bool(has_power),
        "has_full_irradiance": bool(has_full_irr),
        "has_partial_irradiance": bool(has_partial_irr),
        "power_source_column": str(power_src_col) if power_src_col else None,
        "column_mapping": {k: str(v) for k, v in rename.items()},
    }
    return out, info
