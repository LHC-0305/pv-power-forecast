"""Example 1: run default public benchmark and export CSV / Excel to examples/output/.

Run from repository root:
    python examples/run_public_benchmark.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pv_forecast.config import FEATURE_MODE_NWP, ModelParams, PhysicsParams  # noqa: E402
from pv_forecast.data import (  # noqa: E402
    load_nwp_forecast,
    load_public_weather,
    prepare_forecast_dataset,
    split_summary,
)
from pv_forecast.models import run_benchmark  # noqa: E402
from pv_forecast.reporting import to_csv_bytes, to_excel_bytes  # noqa: E402


def main() -> None:
    """Execute reproducible public benchmark and save tabular deliverables."""
    nwp_df, nwp_meta = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    phys = PhysicsParams()
    params = ModelParams()

    print(
        "数据口径：输入 = JMA GSM 提前 24h 预报（Open-Meteo Previous Runs），目标 = ERA5 实际气象驱动物理参考功率。"
    )
    ds = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)
    res = run_benchmark(ds, phys, params, feature_mode=FEATURE_MODE_NWP)

    print("\n切分规模：")
    print(split_summary(ds, res["masks"]).to_string(index=False))
    print("\n独立测试集（2024 全年）指标汇总：")
    cols = ["模型", "MAE原始_kW", "MAE后处理_kW", "RMSE后处理_kW", "R2后处理", "MAE技巧评分_vs持续法_pct"]
    print(res["summary_test"][cols].round(4).to_string(index=False))

    tm = res["masks"]["test"]
    detail = ds.loc[tm, ["timestamp", "y_true_kw", "fc_cloudcover", "is_night"]].reset_index(drop=True)
    for k in ("persistence", "ridge", "random_forest", "hgb"):
        detail[f"{k}_pred_post_kw"] = res["pred_post"][k][tm]

    out_dir = REPO_ROOT / "examples" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "public_benchmark_test_predictions.csv"
    xlsx_path = out_dir / "public_benchmark_metrics.xlsx"
    csv_path.write_bytes(to_csv_bytes(detail))
    xlsx_path.write_bytes(
        to_excel_bytes(
            {
                "测试集汇总": res["summary_test"].round(6),
                "全口径长表": res["metrics_long"].round(6),
                "天气分组": res["by_weather"].round(6),
                "季节分组": res["by_season"].round(6),
                "特征重要性": res["feature_importance"].round(6),
            }
        )
    )
    print(f"\n已写出示例产物（被 .gitignore 忽略，不入库）：\n  - {csv_path}\n  - {xlsx_path}")
    print(f"NWP 快照 SHA-256：{nwp_meta['csv_sha256']}")


if __name__ == "__main__":
    main()
