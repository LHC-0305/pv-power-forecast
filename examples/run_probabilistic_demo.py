#!/usr/bin/env python3
"""Runnable example: daylight quantile HGB, Mondrian conformal calibration and walk-forward backtest.

Usage:
    python examples/run_probabilistic_demo.py                          # full 3-fold run, CSVs -> examples/output/
    python examples/run_probabilistic_demo.py --quick --csv-dir DIR    # 2-fold walk-forward + custom CSV dir

Data: Open-Meteo JMA GSM 24h-ahead NWP forecast (CC BY 4.0); target: ERA5-driven physics reference power (not plant SCADA).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    """Run probabilistic pipeline example and export CSV tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv-dir", type=Path, default=REPO_ROOT / "examples" / "output", help="CSV 输出目录（已 gitignore）"
    )
    parser.add_argument("--quick", action="store_true", help="滚动回测折数减为 2 折以加速演示")
    args = parser.parse_args(argv)

    from pv_forecast.config import FEATURE_MODE_NWP, ModelParams, PhysicsParams
    from pv_forecast.data import load_nwp_forecast, load_public_weather, prepare_forecast_dataset
    from pv_forecast.probabilistic import run_probabilistic_benchmark
    from pv_forecast.reporting import to_csv_bytes

    phys, params = PhysicsParams(), ModelParams()
    nwp_df, _ = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    ds = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)

    print("=" * 76)
    print("P2 示例：白天分位数 HGB + 昼/夜分组保形校准 + 滚动回测 + 爬坡预警")
    print("=" * 76)
    print(
        "数据声明：NWP 为 Open-Meteo JMA GSM 24h 预报（CC BY 4.0）；目标为 ERA5 驱动物理参考功率（非电站 SCADA 实测）。"
    )

    res = run_probabilistic_benchmark(
        ds,
        phys,
        params,
        feature_mode=FEATURE_MODE_NWP,
        nominal_coverage=0.90,
        ramp_threshold_pct=0.20,
        walk_splits=2 if args.quick else 3,
        train_ratio=0.8,
    )
    print(f"\n[1] 点预测精度对比：\n{res['point_table'].round(4).to_string(index=False)}")
    print(
        f"\n[2] 区间覆盖与校准对比（朴素全局 CQR δ = {res['delta_cqr_naive_kw']:.4f} kW，昼间 CQR δ = {res['delta_cqr_kw']:.4f} kW）："
    )
    print(
        res["interval_table"][
            [
                "区间方法",
                "总体PICP_pct",
                "白天PICP_pct",
                "夜间PICP_pct",
                "白天平均宽度_kW",
                "Winkler区间得分_kW",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    print(
        f"\n[3] 爬坡事件预警（阈值 {res['ramp_table'].iloc[0]['爬坡阈值_kW']:.2f} kW/h）：\n{res['ramp_table'].round(4).to_string(index=False)}"
    )
    print(f"\n[4] 扩展窗滚动回测：\n{res['walk_forward'].round(3).to_string(index=False)}")

    args.csv_dir.mkdir(parents=True, exist_ok=True)
    for fname, df in (
        ("prob_point_metrics.csv", res["point_table"]),
        ("prob_interval_comparison.csv", res["interval_table"]),
        ("prob_walk_forward.csv", res["walk_forward"]),
        ("prob_test_detail_sample.csv", res["test_detail"].head(2000)),
    ):
        (args.csv_dir / fname).write_bytes(to_csv_bytes(df))
    print(f"\n[OK] CSV 已导出到目录：{args.csv_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
