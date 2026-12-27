"""Fetch / verify bundled public weather snapshots from Open-Meteo (CC BY 4.0 attribution).

Network fetching is NEVER run automatically by tests, Streamlit startup or CI. Users who want to
reproduce or refresh the raw downloads can run this script explicitly.

Examples:
    python scripts/fetch_public_weather.py --verify-only        # offline SHA-256 + continuity check
    python scripts/fetch_public_weather.py --fetch --dataset nwp    # re-download JMA GSM previous_day1
    python scripts/fetch_public_weather.py --fetch --dataset era5   # re-download ERA5 archive

Open-Meteo license & terms:
- Licence page: https://open-meteo.com/en/licence (data CC BY 4.0, attribution "Weather data by Open-Meteo.com")
- API terms: https://open-meteo.com/en/terms (free API restricted to non-commercial use; offline published
  snapshots carry CC BY 4.0 attribution — review current terms before any commercial deployment).
- Previous Runs docs: https://open-meteo.com/en/docs/previous-runs-api
- Historical Archive (ERA5) docs: https://open-meteo.com/en/docs/historical-weather-api
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pv_forecast.config import DATA_PUBLIC_DIR  # noqa: E402
from pv_forecast.data import (  # noqa: E402
    ERA5_WEATHER_COLUMNS,
    NWP_CORE_COLUMNS,
    load_nwp_forecast,
    load_public_weather,
)

LAT, LON = 39.90, 116.40
START_DATE, END_DATE = "2022-01-01", "2024-12-31"

ERA5_HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "shortwave_radiation",
    "direct_normal_irradiance",
    "diffuse_radiation",
    "wind_speed_10m",
    "cloudcover",
]
NWP_HOURLY = [
    "temperature_2m_previous_day1",
    "relative_humidity_2m_previous_day1",
    "wind_speed_10m_previous_day1",
    "cloudcover_previous_day1",
]


def _http_get_json(url: str, retries: int = 4, timeout_s: int = 120) -> dict:
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pv-power-forecast-open-data/1.0"})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                body = resp.read()
            if body.lstrip().startswith(b"<"):
                raise ValueError(f"接口返回了 HTML 而非 JSON（可能为停机维护页）：{body[:120]!r}")
            return json.loads(body.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[WARN] 请求失败（第 {attempt}/{retries} 次）：{exc}；退避等待后重试…")
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"多次重试仍失败：{last_err}")


def _build_nwp() -> tuple[pd.DataFrame, dict, str]:
    params = urllib.parse.urlencode(
        {
            "latitude": LAT,
            "longitude": LON,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "hourly": ",".join(NWP_HOURLY),
            "models": "jma_gsm",
            "timezone": "Asia/Shanghai",
        }
    )
    url = f"https://previous-runs-api.open-meteo.com/v1/forecast?{params}"
    raw = _http_get_json(url)
    h = raw["hourly"]
    rename = {
        "time": "timestamp",
        "temperature_2m_previous_day1": "temperature_2m",
        "relative_humidity_2m_previous_day1": "relative_humidity_2m",
        "wind_speed_10m_previous_day1": "wind_speed_10m",
        "cloudcover_previous_day1": "cloudcover",
    }
    df = pd.DataFrame({rename[k]: h[k] for k in rename})[NWP_CORE_COLUMNS]
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%dT%H:%M").dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    null_cnt = int(df.isna().sum().sum())
    if null_cnt > 0:
        raise ValueError(
            f"下载的 JMA GSM 预报含 {null_cnt} 个缺失值；为遵守不编造原则，脚本拒绝插值补写，已中止落盘。"
        )
    meta = {
        "data_label": "公开数值天气预报（NWP）：JMA GSM 全球模式提前 1 天预报（非实测、非再分析）",
        "source_name": "Open-Meteo Previous Model Runs API (model=jma_gsm)",
        "lead_time_convention": "变量后缀 _previous_day1 按 Open-Meteo 官方文档定义为“有效时间前 24 小时作出的预报值”",
        "api_url": url,
        "api_docs": "https://open-meteo.com/en/docs/previous-runs-api",
        "license": "CC BY 4.0 (attribution required)",
        "attribution": "Weather data by Open-Meteo.com",
        "terms_url": "https://open-meteo.com/en/terms",
        "latitude": LAT,
        "longitude": LON,
        "timezone": "Asia/Shanghai",
        "start_date": START_DATE,
        "end_date": END_DATE,
        "rows": int(len(df)),
        "columns": NWP_CORE_COLUMNS,
    }
    fname = "open_meteo_jma_gsm_day1_beijing_2022_2024.csv"
    return df, meta, fname


def _build_era5() -> tuple[pd.DataFrame, dict, str]:
    params = urllib.parse.urlencode(
        {
            "latitude": LAT,
            "longitude": LON,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "hourly": ",".join(ERA5_HOURLY),
            "models": "era5",
            "timezone": "Asia/Shanghai",
        }
    )
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
    raw = _http_get_json(url)
    h = raw["hourly"]
    df = pd.DataFrame({c: h[c] for c in ERA5_WEATHER_COLUMNS})
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="%Y-%m-%dT%H:%M").dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    null_cnt = int(df.isna().sum().sum())
    if null_cnt > 0:
        raise ValueError(f"下载的 ERA5 再分析含 {null_cnt} 个缺失值；拒绝插值编造，已中止落盘。")
    meta = {
        "data_label": "公开再分析气象（ERA5）：用于驱动物理参考功率目标（非 NWP 预报）",
        "source_name": "Open-Meteo Historical Weather API (ERA5 reanalysis)",
        "api_url": url,
        "api_docs": "https://open-meteo.com/en/docs/historical-weather-api",
        "license": "CC BY 4.0 (attribution required)",
        "attribution": "Weather data by Open-Meteo.com",
        "terms_url": "https://open-meteo.com/en/terms",
        "latitude": LAT,
        "longitude": LON,
        "timezone": "Asia/Shanghai",
        "start_date": START_DATE,
        "end_date": END_DATE,
        "rows": int(len(df)),
        "columns": ERA5_WEATHER_COLUMNS,
    }
    fname = "open_meteo_beijing_2022_2024.csv"
    return df, meta, fname


def verify_only() -> int:
    nwp_df, nwp_meta = load_nwp_forecast(verify_hash=True)
    era5_df, era5_meta = load_public_weather(verify_hash=True)
    print(f"[OK] JMA GSM NWP snapshot verified: {len(nwp_df)} rows, SHA-256={nwp_meta['csv_sha256']}")
    print(f"[OK] ERA5 archive snapshot verified: {len(era5_df)} rows, SHA-256={era5_meta['csv_sha256']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch or verify Open-Meteo public weather snapshots.")
    parser.add_argument("--verify-only", action="store_true", help="Offline verification only (no network).")
    parser.add_argument(
        "--fetch", action="store_true", help="Explicitly allow network download and overwrite CSVs."
    )
    parser.add_argument("--dataset", choices=["nwp", "era5", "all"], default="all")
    args = parser.parse_args()

    if args.verify_only:
        return verify_only()
    if not args.fetch:
        parser.error("默认不访问网络。离线校验请加 --verify-only；确认联网下载覆盖请加 --fetch。")

    targets = ["nwp", "era5"] if args.dataset == "all" else [args.dataset]
    for ds_key in targets:
        df, meta, fname = _build_nwp() if ds_key == "nwp" else _build_era5()
        csv_path = DATA_PUBLIC_DIR / fname
        meta_path = csv_path.with_suffix(".meta.json")
        meta["file_name"] = fname
        meta["retrieved_at_utc"] = datetime.now(UTC).isoformat()
        csv_bytes = df.to_csv(index=False, lineterminator="\n").encode("utf-8")
        digest = hashlib.sha256(csv_bytes).hexdigest()
        meta["csv_sha256"] = digest
        csv_path.write_bytes(csv_bytes)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Saved {csv_path} ({len(df)} rows, SHA-256={digest})")
        if args.dataset == "all":
            time.sleep(2.0)  # polite delay between API calls
    return verify_only()


if __name__ == "__main__":
    raise SystemExit(main())
