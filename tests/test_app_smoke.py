"""End-to-end Streamlit AppTest tests (default tabs, metric values, upload roundtrip and ablation)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from pv_forecast.config import (
    FEATURE_MODE_LABELS,
    FEATURE_MODE_NWP,
    FEATURE_MODE_POSTHOC,
    ModelParams,
    PhysicsParams,
)
from pv_forecast.data import (
    build_upload_template_df,
    load_nwp_forecast,
    load_public_weather,
    prepare_forecast_dataset,
)
from pv_forecast.models import regression_metrics, run_benchmark
from pv_forecast.reporting import to_csv_bytes

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = str(REPO_ROOT / "app.py")


@pytest.mark.slow
def test_app_default_tabs_metrics_and_on_demand_exports():
    # UI KPI cards must faithfully render the LIVE model trained on this machine (exact equality),
    # NOT a frozen Windows-generated JSON snapshot: MSVC vs GCC floating-point tails shift RandomForest
    # MAE by ~0.3 W (0.016%) across OSes, which can flip the 2-decimal skill score rounding boundary.
    # Cross-OS numerical consistency of the snapshot itself is verified with explicit tolerances in
    # ``test_live_mode_a_benchmark_within_snapshot_tolerance`` and ``export_readme_figures.py --check``.
    nwp_df, _ = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    phys = PhysicsParams()
    ds_pub = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)
    res_live = run_benchmark(ds_pub, phys, ModelParams(), train_ratio=0.8, feature_mode=FEATURE_MODE_NWP)
    s_live = res_live["summary_test"]
    best = s_live.loc[s_live["MAE后处理_kW"].idxmin()]

    at = AppTest.from_file(APP_PATH, default_timeout=240)
    at.run()
    assert not at.exception, f"默认首屏异常：{at.exception}"
    assert len(at.tabs) == 7
    expected_metrics = [
        f"{best['MAE后处理_kW']:.2f} kW",
        f"{best['RMSE后处理_kW']:.2f} kW",
        f"{best['MAE技巧评分_vs持续法_pct']:+.2f}%",
        f"{int(best['样本小时数']):,} h",
    ]
    actual_metrics = [m.value for m in at.metric[:4]]
    assert actual_metrics == expected_metrics, (
        f"界面 KPI 与当前环境实时模型输出不一致：{actual_metrics} != {expected_metrics}"
    )

    # On-demand full export generation (CSV detail, multi-sheet Excel, self-contained HTML report).
    for cb in at.checkbox:
        if cb.label.startswith("生成完整导出文件"):
            cb.set_value(True)
    at.run(timeout=240)
    assert not at.exception, f"生成完整导出时异常：{at.exception}"
    labels = [db.label for db in at.download_button]
    assert any("测试集预测明细 CSV" in x for x in labels)
    assert any("多工作表 Excel" in x for x in labels)
    assert any("离线自包含 HTML" in x for x in labels)


@pytest.mark.slow
def test_app_upload_template_roundtrip_retrain_and_posthoc_ablation():
    nwp_df, _ = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    phys = PhysicsParams()

    # Expected predictions from default-hyperparameter public pretrained model on June 2024 window.
    ds_pub = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)
    res_core = run_benchmark(ds_pub, phys, ModelParams(), feature_mode="nwp_day_ahead")
    june_idx = np.where((ds_pub["timestamp"] >= "2024-06-01") & (ds_pub["timestamp"] < "2024-07-01"))[0]

    tdf = build_upload_template_df(nwp_df, era5_df, phys, start_date="2024-06-01", hours=720)
    tbytes = to_csv_bytes(tdf)
    from pv_forecast.data import normalize_uploaded_weather

    clean_tpl, _ = normalize_uploaded_weather(tdf.copy())
    ds_up_alone = prepare_forecast_dataset(
        clean_tpl, phys, obs_weather=None, power_kw=clean_tpl["power_kw"].to_numpy()
    )

    at = AppTest.from_file(APP_PATH, default_timeout=240)
    at.run()
    for r in at.radio:
        if r.label == "数据来源":
            r.set_value("上传 CSV 数据")
    at.run(timeout=240)
    assert not at.exception

    # Direct prediction on template CSV (carries power_kw).
    at.file_uploader[0].set_value(("template.csv", tbytes, "text/csv"))
    at.run(timeout=240)
    assert not at.exception, f"模板直接预测异常：{at.exception}"
    ui_sum = at.dataframe[0].value
    for _, row in ui_sum.iterrows():
        code = row["模型代码"]
        if code == "persistence":
            # Standalone uploaded slice has no t-24h power before June 1 00:00 -> first-day daytime lags are NaN.
            raw_p = ds_up_alone["power_lag_24"].to_numpy()
            night_p = ds_up_alone["is_night"].to_numpy()
            post_p = np.where(night_p, 0.0, raw_p)
            fin = np.isfinite(post_p)
            exp_mae = regression_metrics(
                ds_up_alone["y_true_kw"].to_numpy()[fin], post_p[fin], phys.ac_capacity_kw
            )["mae_kw"]
            assert row["样本小时数"] == int(fin.sum())
            assert row["样本小时数"] < 720  # honestly excludes first-day missing lags instead of imputing
        else:
            exp_mae = float(
                regression_metrics(
                    ds_pub["y_true_kw"].to_numpy()[june_idx],
                    np.asarray(res_core["pred_post"][code])[june_idx],
                    phys.ac_capacity_kw,
                )["mae_kw"]
            )
            assert row["样本小时数"] == 720
        assert abs(row["MAE后处理_kW"] - exp_mae) < 1e-4, f"{code} MAE 与核心模型不一致（UI 保留 4 位小数）"

    # Retrain mode on uploaded 720h template.
    for r in at.radio:
        if r.label == "上传数据处理方式":
            r.set_value("retrain")
    at.run(timeout=240)
    assert not at.exception, f"上传切分重训异常：{at.exception}"
    assert len(at.tabs) == 7
    assert len(at.metric) >= 4

    # Switch back to built-in data and enable Mode B (posthoc irradiance) to verify leakage ablation in UI.
    for r in at.sidebar.radio:
        if r.label == "数据来源":
            r.set_value("内置公开双源基准（推荐）")
    for s in at.sidebar.selectbox:
        if s.label == "预测任务口径（特征边界）":
            s.set_value(FEATURE_MODE_LABELS[FEATURE_MODE_POSTHOC])
    at.run(timeout=240)
    assert not at.exception, f"切换到教学对照口径异常：{at.exception}"
    # Second KPI delta string contains R² of best post-processed model (should be ~0.99 in posthoc mode).
    assert "0.99" in str(at.metric[1].delta), f"后验教学对照模式预期 R²≈0.99，实际 delta={at.metric[1].delta}"
