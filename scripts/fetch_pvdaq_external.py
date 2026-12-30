"""Fetch NREL PVDAQ hourly aggregates from public OEDI S3 (no auth) with fuse & SHA-256 checks.

Data provenance & dual-license notice (see NOTICE):
- data.gov dataset page (https://catalog.data.gov/dataset/photovoltaic-data-acquisition-pvdaq-public-datasets)
  declares CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/).
- AWS Open Data Registry oedi-data-lake page (https://registry.opendata.aws/oedi-data-lake/)
  declares "Creative Commons Attribution 3.0 United States License" (CC BY 3.0 US).
- Citation: Deline, C., Perry, K., Deceglie, M., Muller, M., Sekulic, W., & Jordan, D. (2021).
  Photovoltaic Data Acquisition (PVDAQ) Public Datasets. DOE Open Energy Data Initiative (OEDI)/NREL.
  DOI: 10.25984/1846021. Accessed 2026-12-30.

Aggregation & physical conventions (no unit guessing / no unit repair):
- Daily long-format parquet files under s3://oedi-data-lake/pvdaq/parquet/pvdata/ (HTTPS equivalent
  https://oedi-data-lake.s3.amazonaws.com/) are pivoted on `measured_on` (site local time string) by metric_id.
- Hourly local-time averages are computed on fixed columns [ac_power_w, poa_irradiance_w_m2, ambient_temp_c].
- AC power raw values are in Watts (metric metadata raw_units/units = "W", calc_scale = 1). Nighttime inverter
  standby draw (~7 W) is set to 0 when hourly mean POA irradiance < 5 W/m², and negative power is clipped to 0.
- Cross-year peak/capacity fuse: yearly p99.9(hourly AC power W) / (nameplate_kw*1000) must lie in [0.3, 1.15]
  and adjacent-year relative change must be <= 30%. Otherwise fuse TRIPS (exit code 2 on fetch); the script
  never applies guessed unit divisors (such as /100 or /10000 for anomalous sites) to force data to pass.

No raw parquet or hourly CSV dataset body is redistributed in this repository. Cached downloads default to
git-ignored data/external_cache/pvdaq/.

Usage:
    python scripts/fetch_pvdaq_external.py --out-dir data/external_cache/pvdaq            # fetch/aggregate
    python scripts/fetch_pvdaq_external.py --out-dir ... --site-id 33 --verify-only        # verify SHA-256+fuse
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

S3_HTTPS_BASE = "https://oedi-data-lake.s3.amazonaws.com/"
S3_URI_PREFIX = "s3://oedi-data-lake/pvdaq/parquet/pvdata/"
DATAGOV_URL = "https://catalog.data.gov/dataset/photovoltaic-data-acquisition-pvdaq-public-datasets"
AWS_REGISTRY_URL = "https://registry.opendata.aws/oedi-data-lake/"
DATAGOV_LICENSE_URL = "https://creativecommons.org/licenses/by/4.0/"
AWS_LICENSE_URL = "https://creativecommons.org/licenses/by/3.0/us/"
PVDAQ_DOI = "10.25984/1846021"
PVDAQ_CITATION = (
    "Deline, C., Perry, K., Deceglie, M., Muller, M., Sekulic, W., & Jordan, D. (2021). "
    "Photovoltaic Data Acquisition (PVDAQ) Public Datasets. DOE Open Energy Data Initiative (OEDI)/NREL. "
    "DOI: 10.25984/1846021"
)
PVDAQ_ACCESS_DATE = "2026-12-30"
AWS_REQUIRED_ATTRIBUTION = (
    "Department of Energy's Open Energy Data Initiative (OEDI) was accessed on "
    f"{PVDAQ_ACCESS_DATE} from https://registry.opendata.aws/oedi-data-lake."
)

RATIO_MIN = 0.3
RATIO_MAX = 1.15
MAX_YOY_REL_CHANGE = 0.30
NIGHT_IRRADIANCE_THRESHOLD_WM2 = 5.0

# Pre-audited clean sites passing sensor/capacity metadata and 5-year fuse checks (metrics verified on site metadata).
PRECONFIGURED_SITES = {
    "33": {
        "system_id": 33,
        "nameplate_kw": 2.4,
        "ac_metric_id": 584,
        "irr_metric_id": 582,
        "temp_metric_id": 589,
        "ac_sensor_name": "ac_power",
        "irr_sensor_name": "poa_irradiance",
        "temp_sensor_name": "ambient_temp",
        "ac_units": "W",
        "irr_units": "W/m^2",
        "temp_units": "C",
        "years": [2018, 2019, 2020, 2021, 2022],
        "expected_daily_files": 1779,
        "expected_hourly_rows": 43824,
        "expected_csv_sha256": "445682df316df9e422f7f52d7d176decefb4f281773b2326355860da366a7ab7",
        "probe_raw_1min_p999_ratio_by_year": {
            "2018": 0.959,
            "2019": 0.953,
            "2020": 0.951,
            "2021": 0.936,
            "2022": 0.947,
        },
        "probe_note": "1-min raw p50_nonzero ~7.2 W reflects constant nighttime inverter standby floor; daytime curve normal.",
    },
    "10": {
        "system_id": 10,
        "nameplate_kw": 1.12,
        "ac_metric_id": 423,
        "irr_metric_id": 421,
        "temp_metric_id": 428,
        "ac_sensor_name": "ac_power",
        "irr_sensor_name": "poa_irradiance",
        "temp_sensor_name": "ambient_temp",
        "ac_units": "W",
        "irr_units": "W/m^2",
        "temp_units": "C",
        "years": [2015, 2016, 2017, 2018, 2019],
        "expected_daily_files": 1775,
        "expected_hourly_rows": 43450,
        "expected_csv_sha256": "3488ada3864abf82a8ae1e1467793a57f8820c2b8e453adc0cea2e337e8355eb",
        "probe_raw_1min_p999_ratio_by_year": {
            "2015": 1.001,
            "2016": 1.005,
            "2017": 0.988,
            "2018": 0.974,
            "2019": 0.947,
        },
        "probe_note": "1-min raw p999/capacity ratio 0.947-1.005 across 2015-2019; nighttime values not masked in probe.",
    },
}

# Sites tested during selection and tripped by the fuse (recorded honestly, never unit-repaired or used).
TRIPPED_SELECTION_EXAMPLES = [
    {
        "system_id": 1204,
        "nameplate_kw": 78.645,
        "window": "2012-2016",
        "observation": "1-min p99.9/铭牌比 2014=0.858 -> 2015=0.548 (相邻年骤降 36.2% > 30%) 且 2016 年功率全 0 (比值 0.000)，触发熔断。",
    },
    {
        "system_id": 1200,
        "nameplate_kw": 51.84,
        "window": "2015-2019",
        "observation": "1-min p99.9/铭牌比 2015-2018 为 0.909-0.921，2019 年交流功率全 0 (比值 0.000)，触发熔断。",
    },
]

_S3_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}


def list_year_parquet_keys(system_id: int, year: int) -> list[str]:
    """List all daily parquet S3 keys for one PVDAQ system and calendar year via unsigned HTTPS."""
    prefix = f"pvdaq/parquet/pvdata/system_id={system_id}/year={year}/"
    keys: list[str] = []
    token = None
    while True:
        url = f"{S3_HTTPS_BASE}?list-type=2&max-keys=1000&prefix={prefix}"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        with urllib.request.urlopen(url, timeout=30) as resp:
            root = ET.fromstring(resp.read())
        for c in root.findall("s:Contents", _S3_NS):
            k_el = c.find("s:Key", _S3_NS)
            if k_el is not None and k_el.text and k_el.text.endswith(".parquet"):
                keys.append(k_el.text)
        trunc = root.find("s:IsTruncated", _S3_NS)
        if trunc is not None and trunc.text == "true":
            tok_el = root.find("s:NextContinuationToken", _S3_NS)
            token = tok_el.text if tok_el is not None else None
            if not token:
                break
        else:
            break
    return sorted(keys)


def _fetch_one_day(args: tuple[int, str, Path]) -> Path | None:
    """Download one daily parquet into local cache (or reuse existing cache) and return local path."""
    system_id, key, cache_root = args
    parts = key.split("/")
    yv = int(parts[4].split("=")[1])
    mv = int(parts[5].split("=")[1])
    dv = int(parts[6].split("=")[1])
    dest = cache_root / "raw" / str(system_id) / f"{yv:04d}_{mv:02d}_{dv:02d}.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 500:
        return dest
    url = S3_HTTPS_BASE + key
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pv-power-forecast-pvdaq-fetch/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                content = resp.read()
            if len(content) > 200:
                dest.write_bytes(content)
                return dest
        except Exception:
            pass
        time.sleep(0.5 * (attempt + 1))
    return None


def aggregate_hourly_from_frames(frames: list[pd.DataFrame], ac_id: int, irr_id: int, tmp_id: int) -> pd.DataFrame:
    """Pivot long metric_id frames, resample 1h local-time mean, apply documented night floor mask."""
    wide_frames = []
    for df in frames:
        sub = df[df["metric_id"].isin([ac_id, irr_id, tmp_id])]
        wide_frames.append(sub.pivot_table(index="measured_on", columns="metric_id", values="value", aggfunc="mean"))
    full = pd.concat(wide_frames)
    full.index = pd.to_datetime(full.index)
    full = full[~full.index.duplicated(keep="first")].sort_index()
    rename = {ac_id: "ac_power_raw", irr_id: "poa_irradiance_w_m2", tmp_id: "ambient_temp_c"}
    full = full.rename(columns=rename)
    for col in ("ac_power_raw", "poa_irradiance_w_m2", "ambient_temp_c"):
        if col not in full.columns:
            full[col] = float("nan")
    hourly = full[["ac_power_raw", "poa_irradiance_w_m2", "ambient_temp_c"]].resample("1h").mean()
    hourly["ac_power_w"] = (
        hourly["ac_power_raw"]
        .where(hourly["poa_irradiance_w_m2"].fillna(0) >= NIGHT_IRRADIANCE_THRESHOLD_WM2, 0.0)
        .clip(lower=0.0)
    )
    hourly = hourly[["poa_irradiance_w_m2", "ambient_temp_c", "ac_power_w"]]
    hourly.index.name = "timestamp_local"
    return hourly


def hourly_csv_bytes(hourly: pd.DataFrame) -> bytes:
    """Serialize hourly DataFrame deterministically (fixed format & column order) to UTF-8 bytes."""
    out = hourly[["poa_irradiance_w_m2", "ambient_temp_c", "ac_power_w"]].copy()
    out.index.name = "timestamp_local"
    return out.to_csv(index=True, date_format="%Y-%m-%d %H:%M:%S", float_format="%.4f").encode("utf-8")


def check_peak_ratio_fuse(hourly: pd.DataFrame, nameplate_kw: float) -> dict:
    """Cross-year peak/capacity fuse on hourly AC power (p99.9 / nameplate W in [0.3, 1.15], YoY <= 30%).

    Pure rule check with zero unit-conversion repair; returns per-year ratios, YoY changes and trip reasons.
    """
    cap_w = float(nameplate_kw) * 1000.0
    if cap_w <= 0:
        raise ValueError("nameplate_kw must be positive")
    df = hourly.copy()
    df.index = pd.to_datetime(df.index)
    pw = pd.to_numeric(df["ac_power_w"], errors="coerce")
    irr = pd.to_numeric(df["poa_irradiance_w_m2"], errors="coerce")
    valid = pw.notna() & irr.notna() & (pw >= 0) & (pw <= cap_w * 1.15) & (irr >= 0) & (irr <= 1400)
    years: dict[str, dict] = {}
    prev_ratio = None
    tripped: list[dict] = []
    for y, group in df[valid].groupby(df[valid].index.year):
        if len(group) < 500:
            tripped.append({"year": int(y), "reason": f"too few valid hourly points: {len(group)} < 500"})
            prev_ratio = None
            continue
        ratio = float(pd.to_numeric(group["ac_power_w"]).quantile(0.999)) / cap_w
        yoy = None if prev_ratio in (None, 0.0) else abs(ratio - prev_ratio) / prev_ratio
        reasons = []
        if not (RATIO_MIN <= ratio <= RATIO_MAX):
            reasons.append(f"p99.9/capacity ratio {ratio:.4f} outside [{RATIO_MIN}, {RATIO_MAX}]")
        if yoy is not None and yoy > MAX_YOY_REL_CHANGE:
            reasons.append(f"YoY ratio change {yoy * 100:.2f}% > {MAX_YOY_REL_CHANGE * 100:.0f}%")
        if reasons:
            tripped.append({"year": int(y), "reason": "; ".join(reasons)})
        years[str(int(y))] = {"p999_over_capacity": round(ratio, 4), "yoy_rel_change": None if yoy is None else round(yoy, 4)}
        prev_ratio = ratio
    return {
        "passed": len(tripped) == 0,
        "rule": f"yearly hourly p99.9/铭牌 in [{RATIO_MIN}, {RATIO_MAX}] and YoY rel change <= {MAX_YOY_REL_CHANGE * 100:.0f}%",
        "years": years,
        "tripped": tripped,
    }


def fetch_site_hourly(site_key: str, out_dir: Path, workers: int = 16) -> tuple[pd.DataFrame, str, int]:
    """Fetch (or reuse local cache) daily parquets for a preconfigured site and return hourly df, sha256, file count."""
    import pyarrow.parquet as pq

    if site_key not in PRECONFIGURED_SITES:
        raise KeyError(f"未预核站点 {site_key}，可选: {sorted(PRECONFIGURED_SITES)}")
    cfg = PRECONFIGURED_SITES[site_key]
    sid = int(cfg["system_id"])
    tasks: list[tuple[int, str, Path]] = []
    for y in cfg["years"]:
        for key in list_year_parquet_keys(sid, int(y)):
            tasks.append((sid, key, out_dir))
    files: list[Path] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for p in ex.map(_fetch_one_day, tasks):
            if p is not None:
                files.append(p)
    files = sorted(set(files))
    if not files:
        raise RuntimeError(f"未获取到 site {sid} 的任何日 parquet 文件，检查网络连接（不允许合成顶替）。")
    frames = [pq.read_table(f).to_pandas() for f in files]
    hourly = aggregate_hourly_from_frames(
        frames, int(cfg["ac_metric_id"]), int(cfg["irr_metric_id"]), int(cfg["temp_metric_id"])
    )
    blob = hourly_csv_bytes(hourly)
    digest = hashlib.sha256(blob).hexdigest()
    csv_path = out_dir / f"pvdaq_system_{sid}_hourly.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_bytes(blob)
    return hourly, digest, len(files)


def verify_local_hourly_csv(csv_path: Path, expected_sha256: str, nameplate_kw: float) -> dict:
    """Verify local hourly CSV bytes SHA-256 and cross-year peak/capacity fuse; raise on mismatch."""
    blob = Path(csv_path).read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    hourly = pd.read_csv(io.BytesIO(blob), parse_dates=["timestamp_local"], index_col="timestamp_local")
    fuse = check_peak_ratio_fuse(hourly, nameplate_kw)
    if digest != expected_sha256:
        raise ValueError(f"PVDAQ 小时聚合 CSV SHA-256 不匹配: 实得 {digest} != 期望 {expected_sha256}")
    if not fuse["passed"]:
        raise ValueError(f"PVDAQ 跨年峰值/铭牌比熔断未通过: {fuse['tripped']}")
    return {"csv_sha256": digest, "rows": int(len(hourly)), "fuse": fuse}


def main() -> None:
    """CLI entry point for PVDAQ fetch, verification and fuse-gated export."""
    parser = argparse.ArgumentParser(description="Fetch/verify NREL PVDAQ hourly aggregates (no repo mirroring).")
    parser.add_argument("--site-id", default="all", help="预核站号（33 或 10）或 all（默认）")
    parser.add_argument("--out-dir", default="data/external_cache/pvdaq", help="缓存与小时 CSV 输出目录（git-ignored）")
    parser.add_argument("--verify-only", action="store_true", help="仅从本地缓存聚合/读取并核验 SHA-256 与熔断，不访问网络")
    parser.add_argument("--workers", type=int, default=16, help="并发下载线程数")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    targets = sorted(PRECONFIGURED_SITES) if args.site_id == "all" else [str(args.site_id)]
    for site_key in targets:
        cfg = PRECONFIGURED_SITES[site_key]
        sid = int(cfg["system_id"])
        csv_path = out_dir / f"pvdaq_system_{sid}_hourly.csv"
        if args.verify_only and csv_path.exists():
            info = verify_local_hourly_csv(csv_path, cfg["expected_csv_sha256"], cfg["nameplate_kw"])
            print(f"[PVDAQ_VERIFY_PASS] site={site_key} rows={info['rows']} sha256={info['csv_sha256']}")
            continue
        if args.verify_only:
            # Aggregate from already-cached raw daily parquets without network
            import pyarrow.parquet as pq

            files = sorted((out_dir / "raw" / str(sid)).glob("*.parquet"))
            if not files:
                print(f"[PVDAQ_BLOCKED] site={site_key} 本地缓存无原始 parquet: {out_dir / 'raw' / str(sid)}", file=sys.stderr)
                sys.exit(3)
            frames = [pq.read_table(f).to_pandas() for f in files]
            hourly = aggregate_hourly_from_frames(
                frames, int(cfg["ac_metric_id"]), int(cfg["irr_metric_id"]), int(cfg["temp_metric_id"])
            )
            blob = hourly_csv_bytes(hourly)
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            csv_path.write_bytes(blob)
            digest = hashlib.sha256(blob).hexdigest()
            fuse = check_peak_ratio_fuse(hourly, cfg["nameplate_kw"])
            if digest != cfg["expected_csv_sha256"] or not fuse["passed"]:
                print(f"[PVDAQ_VERIFY_FAIL] site={site_key} sha256={digest} fuse_passed={fuse['passed']}", file=sys.stderr)
                sys.exit(2 if not fuse["passed"] else 1)
            print(f"[PVDAQ_VERIFY_PASS] site={site_key} files={len(files)} rows={len(hourly)} sha256={digest}")
            continue
        hourly, digest, n_files = fetch_site_hourly(site_key, out_dir, workers=args.workers)
        fuse = check_peak_ratio_fuse(hourly, cfg["nameplate_kw"])
        print(json.dumps({"site": site_key, "files": n_files, "rows": int(len(hourly)), "csv_sha256": digest, "fuse": fuse}, ensure_ascii=False))
        if not fuse["passed"]:
            print(f"[PVDAQ_FUSE_TRIPPED] site={site_key} 熔断触发，请换站或如实报告，禁止猜测单位换算修正。", file=sys.stderr)
            sys.exit(2)


if __name__ == "__main__":
    main()
