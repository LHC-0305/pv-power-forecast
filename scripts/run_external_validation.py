"""Run real SCADA external validation on PVDAQ stations and write docs/external_validation_results.json.

Scope & honesty boundary:
- The repository's original target series remains a physics-model reference power (NOT measured SCADA), and its
  original R2 = 0.9392 benchmark is UNTOUCHED, not replaced and never mixed with external validation metrics.
- External validation here evaluates REAL measured AC power (`ac_power_w` / 1000 in kW) on pre-audited NREL PVDAQ
  stations (sites 33 and 10), using the repository's own model pipeline `fit_ml_models` + `regression_metrics`.
- Causal isolation (main comparison): features available at prediction time t for target t+1 are ONLY lagged power
  (1h/2h/3h/24h lags and 24h trailing mean ending at t), lagged irradiance/temp observed at t, and deterministic
  calendar/solar time features computed from target timestamp t+1. FUTURE measured irradiance/temp are NEVER in
  main causal features. A separate upper-bound oracle table (explicitly labeled non-executable, post-hoc observed
  target-hour irradiance & temperature) is listed separately.
- Chronological split: sorted by timestamp, first 80% train / last 20% test (no shuffling).
- PVOD is NOT run here because its zip cannot be downloaded without a ScienceDB account FTP credential; its entry
  in the results file is explicitly `status: "blocked"` with `metrics: null` (never synthetic, never substituted).

Usage:
    python scripts/run_external_validation.py \
        --pvdaq-csv-dir /path/to/pvdaq_hourly_csvs \
        --out docs/external_validation_results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pv_forecast.config import ModelParams  # noqa: E402
from pv_forecast.models import fit_ml_models, predict_ml_models, regression_metrics  # noqa: E402
from scripts.fetch_pvdaq_external import (  # noqa: E402
    AWS_LICENSE_URL,
    AWS_REGISTRY_URL,
    AWS_REQUIRED_ATTRIBUTION,
    DATAGOV_LICENSE_URL,
    DATAGOV_URL,
    PRECONFIGURED_SITES,
    PVDAQ_CITATION,
    PVDAQ_DOI,
    TRIPPED_SELECTION_EXAMPLES,
    check_peak_ratio_fuse,
)
from scripts.fetch_pvod_external import (  # noqa: E402
    PVOD_CC_BY_URL,
    PVOD_CITATION,
    PVOD_DOI,
    PVOD_EXPECTED_MD5,
    PVOD_EXPECTED_SIZE_BYTES,
    PVOD_FTP_ENDPOINT,
    PVOD_SCIENCEDB_URL,
    PVOD_VERSION,
    PVOD_ZIP_NAME,
)

HORIZON_H = 1
TRAIN_FRACTION = 0.8
CAUSAL_FEATURE_COLUMNS = [
    "power_lag_1h",
    "power_lag_2h",
    "power_lag_3h",
    "power_lag_24h",
    "power_trailing24_mean",
    "irr_lag_1h",
    "temp_lag_1h",
    "hour_sin",
    "hour_cos",
    "doy_sin",
    "doy_cos",
]
UPPER_BOUND_EXTRA_COLUMNS = ["target_irr_oracle", "target_temp_oracle"]


def build_pvdaq_model_frame(hourly: pd.DataFrame, nameplate_kw: float) -> pd.DataFrame:
    """Clean hourly data and build causal (predict-time available) features for target t+1."""
    cap_w = float(nameplate_kw) * 1000.0
    df = hourly.copy()
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    pw_w = pd.to_numeric(df["ac_power_w"], errors="coerce")
    irr = pd.to_numeric(df["poa_irradiance_w_m2"], errors="coerce")
    tmp = pd.to_numeric(df["ambient_temp_c"], errors="coerce")
    # Physical range mask before lag construction; non-physical points set to NaN and dropped via lag rows.
    bad = (
        pw_w.isna()
        | irr.isna()
        | tmp.isna()
        | (pw_w < -5.0)
        | (pw_w > cap_w * 1.15)
        | (irr < -20.0)
        | (irr > 1400.0)
    )
    pw_w = pw_w.mask(bad)
    irr = irr.mask(bad)
    tmp = tmp.mask(bad)

    out = pd.DataFrame(index=df.index)
    out["timestamp"] = pd.to_datetime(df.index) + pd.Timedelta(hours=HORIZON_H)
    # Target is power at t + HORIZON_H (shift by -HORIZON_H relative to index t)
    out["y_true_kw"] = (pw_w.shift(-HORIZON_H) / 1000.0).to_numpy()
    out["power_lag_1h"] = pw_w.to_numpy()  # at prediction time t, power at t is observed (predicting t+1)
    out["power_lag_2h"] = pw_w.shift(1).to_numpy()
    out["power_lag_3h"] = pw_w.shift(2).to_numpy()
    out["power_lag_24h"] = pw_w.shift(23).to_numpy()  # 24h before target t+1 == t-23 at decision time t
    out["power_trailing24_mean"] = pw_w.rolling(24, min_periods=24).mean().to_numpy()
    out["irr_lag_1h"] = irr.to_numpy()
    out["temp_lag_1h"] = tmp.to_numpy()
    ts_target = out["timestamp"]
    hr = ts_target.dt.hour.to_numpy(dtype=float)
    doy = ts_target.dt.day_of_year.to_numpy(dtype=float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    # Upper-bound oracle columns: FUTURE measured irradiance & temp at target timestamp t+1 (isolated columns)
    out["target_irr_oracle"] = irr.shift(-HORIZON_H).to_numpy()
    out["target_temp_oracle"] = tmp.shift(-HORIZON_H).to_numpy()
    out["power_lag_1h"] = out["power_lag_1h"] / 1000.0
    out["power_lag_2h"] = out["power_lag_2h"] / 1000.0
    out["power_lag_3h"] = out["power_lag_3h"] / 1000.0
    out["power_lag_24h"] = out["power_lag_24h"] / 1000.0
    out["power_trailing24_mean"] = out["power_trailing24_mean"] / 1000.0
    out = out.replace([np.inf, -np.inf], np.nan).dropna().sort_values("timestamp").reset_index(drop=True)
    return out


def evaluate_station_csv(csv_path: Path, site_cfg: dict, params: ModelParams) -> dict:
    """Run main causal comparison and separate upper-bound oracle evaluation on one real PVDAQ CSV."""
    csv_path = Path(csv_path)
    blob = csv_path.read_bytes()
    actual_sha = hashlib.sha256(blob).hexdigest()
    if actual_sha != site_cfg["expected_csv_sha256"]:
        raise ValueError(
            f"{csv_path} SHA-256 {actual_sha} != 期望 {site_cfg['expected_csv_sha256']}，拒绝用未校验数据跑指标"
        )
    hourly = pd.read_csv(csv_path, parse_dates=["timestamp_local"], index_col="timestamp_local")
    fuse = check_peak_ratio_fuse(hourly, site_cfg["nameplate_kw"])
    if not fuse["passed"]:
        raise ValueError(f"站点 {site_cfg['system_id']} 熔断未通过，拒绝跑对照指标: {fuse['tripped']}")

    frame = build_pvdaq_model_frame(hourly, site_cfg["nameplate_kw"])
    n_total = len(frame)
    split_idx = int(n_total * TRAIN_FRACTION)
    train_df = frame.iloc[:split_idx]
    test_df = frame.iloc[split_idx:]
    assert train_df["timestamp"].max() < test_df["timestamp"].min(), "时间顺序划分必须严格不重叠且有序"

    # Verify causal columns invariance under future irradiance/temp perturbation (defensive assertion)
    perturbed = hourly.copy()
    cutoff_ts = hourly.index[len(hourly) // 2]
    fut_mask = perturbed.index > cutoff_ts
    # Perturb within physical cleaning bounds so the sample filter set stays unchanged while future values differ
    perturbed.loc[fut_mask, "poa_irradiance_w_m2"] = (
        hourly.loc[fut_mask, "poa_irradiance_w_m2"] * 0.6 + 40.0
    ).clip(lower=0.0, upper=1000.0)
    perturbed.loc[fut_mask, "ambient_temp_c"] = hourly.loc[fut_mask, "ambient_temp_c"] + 5.0
    frame_pert = build_pvdaq_model_frame(perturbed, site_cfg["nameplate_kw"])
    merged = frame.loc[frame["timestamp"] <= cutoff_ts].merge(
        frame_pert.loc[frame_pert["timestamp"] <= cutoff_ts],
        on="timestamp",
        suffixes=("_orig", "_pert"),
    )
    assert len(merged) > 100
    for col in CAUSAL_FEATURE_COLUMNS:
        assert np.allclose(merged[f"{col}_orig"].to_numpy(), merged[f"{col}_pert"].to_numpy()), (
            f"因果主对照特征 {col} 在扰动未来辐照/温度后发生变化，存在未来泄漏！"
        )

    cap_kw = float(site_cfg["nameplate_kw"])
    y_train = train_df["y_true_kw"].to_numpy(dtype=float)
    y_test = test_df["y_true_kw"].to_numpy(dtype=float)

    # Main causal model group: persistence + Ridge + RF + HGB via repository pipeline
    ml_main = fit_ml_models(train_df, y_train, params, CAUSAL_FEATURE_COLUMNS)
    preds_main = {"persistence_1h": test_df["power_lag_1h"].to_numpy(dtype=float)}
    ml_preds = predict_ml_models(ml_main, test_df, CAUSAL_FEATURE_COLUMNS)
    preds_main.update({k: v for k, v in ml_preds.items()})

    main_results = {}
    for mkey, yhat in preds_main.items():
        m = regression_metrics(y_test, np.asarray(yhat, dtype=float), cap_kw)
        main_results[mkey] = {
            "n_samples": m["n_samples"],
            "mae_kw": round(float(m["mae_kw"]), 4),
            "rmse_kw": round(float(m["rmse_kw"]), 4),
            "r2": round(float(m["r2"]), 4),
            "nrmse_pct": round(float(m["nrmse_pct"]), 2),
        }

    # Upper-bound oracle group (uses post-hoc measured irradiance/temp at target hour; NEVER for execution claims)
    oracle_cols = CAUSAL_FEATURE_COLUMNS + UPPER_BOUND_EXTRA_COLUMNS
    ml_oracle = fit_ml_models(train_df, y_train, params, oracle_cols)
    ml_oracle_preds = predict_ml_models(ml_oracle, test_df, oracle_cols)
    upper_results = {}
    for mkey, yhat in ml_oracle_preds.items():
        m = regression_metrics(y_test, np.asarray(yhat, dtype=float), cap_kw)
        upper_results[mkey] = {
            "n_samples": m["n_samples"],
            "mae_kw": round(float(m["mae_kw"]), 4),
            "rmse_kw": round(float(m["rmse_kw"]), 4),
            "r2": round(float(m["r2"]), 4),
            "nrmse_pct": round(float(m["nrmse_pct"]), 2),
        }

    return {
        "station_id": f"PVDAQ site {site_cfg['system_id']}",
        "system_id": int(site_cfg["system_id"]),
        "nameplate_kw": cap_kw,
        "s3_uri_prefix": f"s3://oedi-data-lake/pvdaq/parquet/pvdata/system_id={site_cfg['system_id']}/",
        "csv_sha256": actual_sha,
        "expected_csv_sha256": site_cfg["expected_csv_sha256"],
        "csv_sha256_match": True,
        "total_hourly_rows": int(len(hourly)),
        "period_start": str(pd.to_datetime(hourly.index).min()),
        "period_end": str(pd.to_datetime(hourly.index).max()),
        "valid_samples_total": int(n_total),
        "train_period": [str(train_df["timestamp"].min()), str(train_df["timestamp"].max())],
        "test_period": [str(test_df["timestamp"].min()), str(test_df["timestamp"].max())],
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "horizon_hours": HORIZON_H,
        "split_rule": "chronological first 80% train / last 20% test (no shuffle)",
        "main_causal_metrics": main_results,
        "upper_bound_oracle_metrics": upper_results,
        "fuse_check": fuse,
        "raw_1min_probe_p999_ratio_by_year": site_cfg["probe_raw_1min_p999_ratio_by_year"],
        "probe_note": site_cfg["probe_note"],
    }


def render_external_validation_block(results: dict) -> str:
    """Render deterministic Markdown block for README external comparison section (verify checks byte equality)."""
    pvdaq = results["datasets"]["pvdaq"]
    lines = [
        "<!-- BEGIN:EXTERNAL_VALIDATION -->",
        "<!-- 本块由 scripts/verify_data_sources.py 根据 docs/external_validation_results.json 渲染，请勿手改 -->",
        "#### 主对照：仅使用预测时点可得的因果输入（提前 1 h 预测实测交流功率）",
        "",
        "输入特征：功率滞后 1/2/3 h 与 24 h 前同刻功率、过去 24 h 滚动均值、`t` 时刻实测辐照与温度（预测 `t+1` 时均已观测）、目标时刻确定性日周期/年周期正余弦。模型复用仓内 `fit_ml_models`（Ridge / RandomForest / HGB，`ModelParams` 默认参数）与 `regression_metrics`（容量归一化 `nRMSE = RMSE / 交流铭牌 × 100%`），另列持续法 `persistence_1h`（`P(t+1)=P(t)`）参照。",
        "",
        "| 站点 | 铭牌容量 (kW) | 时段 | 测试样本数 n | 模型 | MAE (kW) | RMSE (kW) | R² | nRMSE (%) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    model_labels = {
        "persistence_1h": "持续法 persistence_1h",
        "ridge": "Ridge",
        "random_forest": "RandomForest",
        "hgb": "HistGradientBoosting",
    }
    for skey in sorted(pvdaq["stations"]):
        st = pvdaq["stations"][skey]
        per = f"{st['test_period'][0][:10]} ~ {st['test_period'][1][:10]}"
        for mk in ("persistence_1h", "ridge", "random_forest", "hgb"):
            m = st["main_causal_metrics"][mk]
            lines.append(
                f"| {st['station_id']} | {st['nameplate_kw']:.2f} | {per} | {m['n_samples']} | {model_labels[mk]} "
                f"| {m['mae_kw']:.4f} | {m['rmse_kw']:.4f} | {m['r2']:.4f} | {m['nrmse_pct']:.2f} |"
            )
    lines += [
        "",
        "#### 上界对照（单独列示）：事后使用目标时刻实测辐照与温度作为输入（非可事前执行预测）",
        "",
        "> 表注：下表在相同滞后特征基础上额外输入了预测时刻**尚不可得的**目标小时实测辐照/温度，仅作为模型在完美气象输入下的性能上界参照，严禁当作可执行日前/小时前预测能力。",
        "",
        "| 站点 | 铭牌容量 (kW) | 测试样本数 n | 上界模型（含未来实测辐照/温度） | MAE (kW) | RMSE (kW) | R² | nRMSE (%) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for skey in sorted(pvdaq["stations"]):
        st = pvdaq["stations"][skey]
        for mk in ("ridge", "random_forest", "hgb"):
            m = st["upper_bound_oracle_metrics"][mk]
            lines.append(
                f"| {st['station_id']} | {st['nameplate_kw']:.2f} | {m['n_samples']} | {model_labels[mk]}（上界） "
                f"| {m['mae_kw']:.4f} | {m['rmse_kw']:.4f} | {m['r2']:.4f} | {m['nrmse_pct']:.2f} |"
            )
    pvod = results["datasets"]["pvod"]
    lines += [
        "",
        f"- **PVOD 对照状态（blocked，未跑出指标、绝不合成顶替）**：`{pvod['status']}`。卡点：{pvod['blocker']} 期望官方 MD5 `{pvod['expected_md5']}`，自拉取脚本与预处理测试见 `scripts/fetch_pvod_external.py`。",
        "- 结果溯源文件：`docs/external_validation_results.json`（生成脚本 `scripts/run_external_validation.py`）。",
        "<!-- END:EXTERNAL_VALIDATION -->",
    ]
    return "\n".join(lines) + "\n"


def build_results_dict(pvdaq_stations: dict, fetched_on: str) -> dict:
    """Assemble results JSON dict with provenance, checksums and honest PVOD blocked status."""
    return {
        "generated_by": "scripts/run_external_validation.py",
        "generated_on": fetched_on,
        "separation_note": (
            "仓内原目标序列为物理模型参考功率（非实测 SCADA），原基准 R2 0.9392 保留不变；"
            "本文件为真实电站 SCADA（PVDAQ 实测交流功率）外部对照，口径不同，分表呈现，不可直接比较高低或混算。"
        ),
        "datasets": {
            "pvdaq": {
                "status": "computed",
                "retrieved_on": fetched_on,
                "source_pages": {
                    "data_gov": DATAGOV_URL,
                    "aws_registry": AWS_REGISTRY_URL,
                    "doi": f"https://doi.org/{PVDAQ_DOI}",
                },
                "s3_https_base": "https://oedi-data-lake.s3.amazonaws.com/",
                "licenses": {
                    "data_gov_cc_by_4_0": {"url": DATAGOV_LICENSE_URL},
                    "aws_cc_by_3_0_us": {"url": AWS_LICENSE_URL},
                },
                "citation": PVDAQ_CITATION,
                "aws_attribution": AWS_REQUIRED_ATTRIBUTION,
                "stations": pvdaq_stations,
                "tripped_selection_examples": TRIPPED_SELECTION_EXAMPLES,
                "site34_hypothesis_not_used": (
                    "Site 34 容量约 13.4 kW、ac_power_hw 单位跳变(2018-08 前/100 后/10000)与 -0.13%/年退化率"
                    "引自单篇非同行评审诊断研究，仅作待验证假设登记，未硬编码任何单位换算，未选入对照。"
                ),
            },
            "pvod": {
                "status": "blocked",
                "metrics": None,
                "blocker": (
                    "ScienceDB 页面与 API 匿名下载要求登录（前端检查 login token，报 'Please Login ScienceDB'）；"
                    f"需 ScienceDB 账号申请 {PVOD_FTP_ENDPOINT} 只读 FTP 凭据下载，本环境无该凭据。"
                    f"已尝试路径：官方详情页 JSON-LD 元数据/文件列表接口确认 MD5、ScienceDB 前端下载接口、官方 toolkit 说明。"
                ),
                "expected_md5": PVOD_EXPECTED_MD5,
                "expected_size_bytes": PVOD_EXPECTED_SIZE_BYTES,
                "zip_name": PVOD_ZIP_NAME,
                "doi": PVOD_DOI,
                "sciencedb_url": PVOD_SCIENCEDB_URL,
                "version": PVOD_VERSION,
                "license_note": f"ScienceDB 页明示 CC BY 4.0（{PVOD_CC_BY_URL}）与 Note 仅限科研注记并存，按更严者自拉取不镜像。",
                "citation": PVOD_CITATION,
            },
        },
    }


def main() -> None:
    """CLI entry to compute PVDAQ external validation metrics and write result JSON."""
    parser = argparse.ArgumentParser(description="Run PVDAQ real SCADA external validation metrics.")
    parser.add_argument("--pvdaq-csv-dir", required=True, help="含 pvdaq_system_<id>_hourly.csv 的目录")
    parser.add_argument("--out", default="docs/external_validation_results.json", help="输出 JSON 路径")
    parser.add_argument("--retrieved-on", default="2026-12-30", help="数据拉取日期 YYYY-MM-DD")
    args = parser.parse_args()
    csv_dir = Path(args.pvdaq_csv_dir)
    stations: dict = {}
    params = ModelParams()  # n_jobs=1 deterministic defaults
    for skey, cfg in sorted(PRECONFIGURED_SITES.items()):
        csv_p = csv_dir / f"pvdaq_system_{cfg['system_id']}_hourly.csv"
        print(f"[RUN] evaluating PVDAQ site {skey} from {csv_p}", flush=True)
        stations[skey] = evaluate_station_csv(csv_p, cfg, params)
        m = stations[skey]["main_causal_metrics"]["hgb"]
        print(
            f"[DONE] site {skey} HGB causal MAE={m['mae_kw']} RMSE={m['rmse_kw']} R2={m['r2']} nRMSE={m['nrmse_pct']}%",
            flush=True,
        )
    results = build_results_dict(stations, args.retrieved_on)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
