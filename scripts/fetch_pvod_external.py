"""PVOD v1.0 (ScienceDB, China 10 stations) self-fetch guide, MD5 gate and B-04 preprocessing rules.

License & citation (see README and manifest `pvod_v1_scidb_external_validation`):
- ScienceDB page: https://www.scidb.cn/en/detail?dataSetId=f8f3d7af144f441795c5781497e56b62
  DOI: 10.11922/sciencedb.01094, Version V5 (5.0.0), zip `PVODatasets_v1.0.zip` (7,983,824 bytes).
- Official file MD5: 5cb8ebfb4cdc99973deacf1bea8bacc3 (file id 591c58f20a621dbc4526dc91c0214cf6).
- Page declares CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/) while the body Note ALSO requires
  "used only for scientific research purposes" and citation of Yao et al., Solar Energy 2021. We follow the
  STRICTER combined rule: developer self-download + checksum verification + citation, NO mirroring of data body.
- Citation: Yao, T., Wang, J., Wu, H., Zhang, P., Li, S., & Wang, Y. (2021). A photovoltaic power output
  dataset: Multi-source photovoltaic power output dataset with Python toolkit. Solar Energy, 230, 122-130.
  DOI: 10.1016/j.solener.2021.09.050. Official toolkit: https://github.com/yaotc/PVODataset

Blocked download reality (verified 2026-12-30, do NOT retry anonymous download or synthesize substitutes):
- Anonymous HTTP/FTP download and unauthenticated frontend download API return "Please Login ScienceDB"
  (frontend checks login token). Download requires a ScienceDB user account to apply for a read-only FTP
  account on ftp.scidb.cn:2121. Without user credentials this environment CANNOT fetch the zip; evaluation on
  PVOD is therefore honestly reported as `blocked` and never substituted with synthetic or other datasets.

Feature causality & unit/timezone rules (B-04):
- ONLY `lmd_*` (co-located observed meteorological measurements) columns are allowed as features; `nwp_*`
  weather forecast columns are DISABLED because their exact forecast lead time is unverified (leakage risk).
- Power column `power` in station files is in MW, while `metadata.csv` `Capacity` is in kW (factor 1000).
- `date_time` in station files is UTC and must be shifted by +8 hours to Beijing time (UTC+8).

Manual placement path: data/external_cache/pvod/PVODatasets_v1.0.zip (git-ignored).
Run offline constant check: python scripts/fetch_pvod_external.py --check-offline
Run zip verification + preprocessing: python scripts/fetch_pvod_external.py --zip data/external_cache/pvod/PVODatasets_v1.0.zip
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

PVOD_EXPECTED_MD5 = "5cb8ebfb4cdc99973deacf1bea8bacc3"
PVOD_EXPECTED_SIZE_BYTES = 7983824
PVOD_ZIP_NAME = "PVODatasets_v1.0.zip"
PVOD_SCIENCEDB_DATASET_ID = "f8f3d7af144f441795c5781497e56b62"
PVOD_VERSION = "V5"
PVOD_DOI = "10.11922/sciencedb.01094"
PVOD_SCIENCEDB_URL = (
    f"https://www.scidb.cn/en/detail?dataSetId={PVOD_SCIENCEDB_DATASET_ID}"
)
PVOD_DOI_URL = f"https://doi.org/{PVOD_DOI}"
PVOD_CC_BY_URL = "https://creativecommons.org/licenses/by/4.0/"
PVOD_CITATION = (
    "Yao, T., Wang, J., Wu, H., Zhang, P., Li, S., & Wang, Y. (2021). "
    "A photovoltaic power output dataset: Multi-source photovoltaic power output dataset with Python toolkit. "
    "Solar Energy, 230, 122-130. DOI: 10.1016/j.solener.2021.09.050"
)
PVOD_FTP_ENDPOINT = "ftp.scidb.cn:2121"
PVOD_DEFAULT_ZIP_REL = f"data/external_cache/pvod/{PVOD_ZIP_NAME}"
PVOD_METADATA_POWER_SCALE_MW_TO_KW = 1000.0
PVOD_UTC_OFFSET_HOURS = 8
PVOD_EXPECTED_ROWS = 271968
PVOD_FREQ_MINUTES = 15

# Official source-file column names per PVODataset toolkit README (power in MW, date_time in UTC).
PVOD_POWER_COLUMN = "power"
PVOD_TIME_COLUMN = "date_time"


def select_pvod_lmd_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return ONLY lmd_* observed feature columns (nwp_* disabled: forecast lead time unverified)."""
    lmd_cols = [c for c in df.columns if str(c).startswith("lmd_")]
    if not lmd_cols:
        raise ValueError("输入缺少 lmd_* 同址实测气象特征列；nwp_* 提前期未核，拒绝替代使用。")
    return sorted(lmd_cols)


def build_pvod_causal_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix strictly from lmd_* columns (explicitly excludes nwp_* and power target)."""
    cols = select_pvod_lmd_feature_columns(df)
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    if out.isna().any().any():
        out = out.interpolate(method="linear", limit_direction="both")
    return out


def convert_pvod_power_mw_to_kw(power_mw: np.ndarray | pd.Series) -> np.ndarray:
    """Convert PVOD `power` series from MW to kW (multiply by 1000)."""
    return np.asarray(power_mw, dtype=float) * PVOD_METADATA_POWER_SCALE_MW_TO_KW


def compute_pvod_capacity_factor(power_mw: np.ndarray | pd.Series, capacity_kw: float) -> np.ndarray:
    """Capacity factor = (power MW * 1000) / metadata Capacity (kW). Tests catch factor-1000 errors."""
    if capacity_kw <= 0:
        raise ValueError("metadata Capacity (kW) 必须为正数")
    return convert_pvod_power_mw_to_kw(power_mw) / float(capacity_kw)


def convert_pvod_utc_to_utc8(ts_utc) -> pd.Series:
    """Convert PVOD `date_time` (UTC strings) to naive UTC+8 local timestamps (UTC+8h shift)."""
    ts = pd.to_datetime(pd.Series(list(ts_utc)), utc=True)
    return ts.dt.tz_localize(None) + pd.Timedelta(hours=PVOD_UTC_OFFSET_HOURS)


def verify_pvod_zip_bytes(path: Path) -> None:
    """Check existence, byte size and official MD5 of manually downloaded PVOD zip; raise loudly on failure."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"[PVOD BLOCKED] 未找到 PVOD 数据本体：{path}。\n"
            f"卡点：ScienceDB 匿名下载/未登录接口被拒（'Please Login ScienceDB'），需在 ScienceDB 登录账号并申请 "
            f"{PVOD_FTP_ENDPOINT} 只读 FTP 账号后下载官方压缩包 {PVOD_ZIP_NAME}。\n"
            f"人工下载与放置步骤：\n"
            f"  1. 浏览器登录 https://www.scidb.cn/ 打开 {PVOD_SCIENCEDB_URL}（DOI {PVOD_DOI}，版本 {PVOD_VERSION}）下载 zip；\n"
            f"     或使用已申请的 FTP 只读凭据连接 {PVOD_FTP_ENDPOINT} 拉取 {PVOD_ZIP_NAME}。\n"
            f"  2. 将 zip 放到人工放置路径：{PVOD_DEFAULT_ZIP_REL}（或通过 --zip 指定路径）。\n"
            f"  3. 校验 MD5：期望 {PVOD_EXPECTED_MD5}（Linux 命令 `md5sum <zip路径>`；Windows `certutil -hashfile <zip路径> MD5`），"
            f"期望字节大小 {PVOD_EXPECTED_SIZE_BYTES}。\n"
            f"红线：不使用合成数据或其他数据集顶替，不将本体提交进 git。"
        )
    actual_size = path.stat().st_size
    digest = hashlib.md5(path.read_bytes()).hexdigest()
    if actual_size != PVOD_EXPECTED_SIZE_BYTES or digest != PVOD_EXPECTED_MD5:
        raise ValueError(
            f"[PVOD CHECKSUM FAIL] {PVOD_ZIP_NAME} 校验失败：实得 MD5={digest}、大小={actual_size} B；"
            f"期望 MD5={PVOD_EXPECTED_MD5}、大小={PVOD_EXPECTED_SIZE_BYTES} B。"
            f"请从 {PVOD_SCIENCEDB_URL} 重新下载官方 v1.0 (V5) 原包后按步骤核对。"
        )


def load_verified_pvod_station(zip_path: Path, station_inner_path: str, capacity_kw: float) -> pd.DataFrame:
    """After MD5 pass, extract one station CSV from zip and apply lmd_* selection, MW->kW and UTC->UTC+8."""
    verify_pvod_zip_bytes(Path(zip_path))
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(station_inner_path) as f:
            raw = pd.read_csv(f)
    lmd_x = build_pvod_causal_feature_frame(raw)
    out = lmd_x.copy()
    ts_utc8 = convert_pvod_utc_to_utc8(raw[PVOD_TIME_COLUMN])
    # Format to canonical naive UTC+8 strings without timezone objects for downstream joins
    out.insert(0, "timestamp_utc8", ts_utc8.dt.strftime("%Y-%m-%d %H:%M:%S"))
    out["power_kw"] = convert_pvod_power_mw_to_kw(raw[PVOD_POWER_COLUMN])
    out["capacity_factor"] = compute_pvod_capacity_factor(raw[PVOD_POWER_COLUMN], capacity_kw)
    return out


def main() -> None:
    """CLI: verify manual PVOD zip and print preprocessing summary, or offline constant check."""
    parser = argparse.ArgumentParser(description="PVOD v1.0 self-fetch checksum gate and lmd-only preprocessing.")
    parser.add_argument("--zip", default=PVOD_DEFAULT_ZIP_REL, help="人工下载的 PVOD zip 路径")
    parser.add_argument("--check-offline", action="store_true", help="仅检查常量与 manifest 一致性（离线）")
    args = parser.parse_args()
    if args.check_offline:
        import json

        mf = json.loads((REPO_ROOT / "docs/data_sources.json").read_text(encoding="utf-8"))
        by_id = {s["id"]: s for s in mf["sources"]}
        mv = by_id["pvod_v1_scidb_external_validation"]["model_values"]
        assert mv["md5"] == PVOD_EXPECTED_MD5 and mv["size_bytes"] == PVOD_EXPECTED_SIZE_BYTES
        print("PVOD_OFFLINE_CONSTANTS_OK md5=" + PVOD_EXPECTED_MD5)
        return
    try:
        verify_pvod_zip_bytes(Path(args.zip))
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(3)
    print(f"[PVOD_ZIP_VERIFIED] MD5={PVOD_EXPECTED_MD5} size={PVOD_EXPECTED_SIZE_BYTES} B")
    print("预处理口径：仅使用 lmd_*（禁用 nwp_* 提前期未核）；power MW×1000→kW；date_time UTC+8h→UTC+8。")


if __name__ == "__main__":
    main()
