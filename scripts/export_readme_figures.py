"""Generate README figures and machine-checked benchmark results JSON.

Usage:
    python scripts/export_readme_figures.py           # recompute, save PNGs + JSON, print tables
    python scripts/export_readme_figures.py --check   # verify JSON/README/PNGs AND live Mode A benchmark
                                                    # reconciles with snapshot within cross-compiler tolerances
                                                    # (append --no-live-benchmark for static-only check)

All metrics are computed by ``pv_forecast.models.run_benchmark`` with default parameters on the
bundled public JMA GSM day-ahead NWP + ERA5 weather snapshots. No hardcoded metric values exist here.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pv_forecast.config import (  # noqa: E402
    FEATURE_MODE_NWP,
    FEATURE_MODE_POSTHOC,
    MODEL_ORDER,
    SEASON_ORDER,
    WEATHER_ORDER,
    ModelParams,
    PhysicsParams,
)
from pv_forecast.data import (  # noqa: E402
    load_nwp_forecast,
    load_public_weather,
    prepare_forecast_dataset,
    split_summary,
)
from pv_forecast.models import run_benchmark  # noqa: E402
from pv_forecast.plots import (  # noqa: E402
    fig_error_analysis,
    fig_feature_importance,
    fig_metrics_comparison,
    fig_typical_days_forecast,
    select_representative_days,
)
from pv_forecast.reporting import setup_cjk_font  # noqa: E402

JSON_PATH = REPO_ROOT / "docs" / "benchmark_results.json"
IMAGES_DIR = REPO_ROOT / "docs" / "images"
README_PATH = REPO_ROOT / "README.md"

PNG_FILES = [
    "01_typical_days_forecast.png",
    "02_metrics_comparison.png",
    "03_feature_importance.png",
    "04_error_analysis.png",
]


def _summary_md_rows(summary_df) -> list[str]:
    rows = []
    for _, r in summary_df.iterrows():
        rows.append(
            f"| {r['模型']} | {r['MAE原始_kW']:.2f} | {r['MAE后处理_kW']:.2f} | "
            f"{r['RMSE后处理_kW']:.2f} | {r['R2后处理']:.4f} | "
            f"{r['nRMSE后处理_pct']:.2f}% | {r['MAE技巧评分_vs持续法_pct']:+.2f}% |"
        )
    return rows


def _weather_md_rows(by_weather) -> list[str]:
    rows = []
    for w in WEATHER_ORDER:
        sub = by_weather[by_weather["天气类型"] == w].set_index("模型代码")
        if sub.empty:
            continue
        vals = " | ".join(f"{sub.loc[k, 'MAE_kW']:.2f}" for k in MODEL_ORDER)
        rows.append(f"| {w} | {vals} |")
    return rows


def _season_md_rows(by_season) -> list[str]:
    rows = []
    for s in SEASON_ORDER:
        sub = by_season[by_season["季节"] == s].set_index("模型代码")
        if sub.empty:
            continue
        vals = " | ".join(f"{sub.loc[k, 'MAE_kW']:.2f}" for k in MODEL_ORDER)
        rows.append(f"| {s} | {vals} |")
    return rows


# Cross-platform tolerances for MSVC (Windows wheels) vs GCC (manylinux wheels) floating-point
# summation / tree-split tie-breaking differences in RandomForest / HGB predictions.
# Measured Windows-vs-Linux max relative MAE/RMSE drift on identical package versions: ~1.6e-4 (0.016%),
# MAE skill score drift: ~0.008 percentage points. Tolerances below give >10x headroom while still
# catching real data/feature/parameter drift (which shifts MAE by percent to tens of percent).
LIVE_REL_TOL = 2e-3
LIVE_R2_ABS_TOL = 2e-4
LIVE_SKILL_ABS_TOL_PP = 0.05


def _collect_environment() -> dict:
    """Record package versions and compiler of the machine that produced benchmark_results.json."""
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "python_compiler": platform.python_compiler(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }


def compute_live_mode_a_summary():
    """Train & evaluate Mode A (default day-ahead NWP, train_ratio=0.8) with repository defaults."""
    setup_cjk_font()
    nwp_df, _ = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    phys = PhysicsParams()
    ds = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)
    res = run_benchmark(ds, phys, ModelParams(), feature_mode=FEATURE_MODE_NWP)
    return res["summary_test"]


def ui_kpi_strings_from_summary(summary_df) -> list[str]:
    """Format the 4 overview KPI cards exactly as ``ui/dashboard.py`` renders them."""
    best_row = summary_df.loc[summary_df["MAE后处理_kW"].idxmin()]
    return [
        f"{best_row['MAE后处理_kW']:.2f} kW",
        f"{best_row['RMSE后处理_kW']:.2f} kW",
        f"{best_row['MAE技巧评分_vs持续法_pct']:+.2f}%",
        f"{int(best_row['样本小时数']):,} h",
    ]


def reconcile_live_with_snapshot(doc: dict, summary_test) -> dict:
    """Numerically reconcile a fresh Mode A run against saved snapshot with explicit tolerances."""
    saved_records = doc["raw"]["summary_test_nwp"]
    saved_by_code = {r["模型代码"]: r for r in saved_records}
    live_by_code = {str(r["模型代码"]): r for _, r in summary_test.iterrows()}
    errors: list[str] = []
    if set(saved_by_code) != set(live_by_code):
        return {
            "ok": False,
            "errors": [f"模型代码集合不一致：{sorted(live_by_code)} != {sorted(saved_by_code)}"],
            "max_mae_rmse_rel_diff": float("nan"),
            "max_r2_abs_diff": float("nan"),
            "max_skill_abs_diff_pp": float("nan"),
            "markdown_rows_exact_match": False,
            "ui_kpis_live": ui_kpi_strings_from_summary(summary_test),
            "ui_kpis_exact_match_snapshot": False,
        }

    max_rel = 0.0
    max_r2 = 0.0
    max_skill = 0.0
    for code, sr in saved_by_code.items():
        lr = live_by_code[code]
        for col in ("MAE后处理_kW", "RMSE后处理_kW"):
            sv, lv = float(sr[col]), float(lr[col])
            rel = abs(lv - sv) / max(abs(sv), 1e-12)
            max_rel = max(max_rel, rel)
            if not math.isclose(lv, sv, rel_tol=LIVE_REL_TOL, abs_tol=1e-6):
                errors.append(
                    f"{code}.{col}: 实时 {lv:.8f} 与快照 {sv:.8f} 相对偏差 {rel:.4%} 超容差 {LIVE_REL_TOL:.1%}"
                )
        sr2, lr2 = float(sr["R2后处理"]), float(lr["R2后处理"])
        max_r2 = max(max_r2, abs(lr2 - sr2))
        if abs(lr2 - sr2) > LIVE_R2_ABS_TOL:
            errors.append(
                f"{code}.R2后处理: 实时 {lr2:.6f} 与快照 {sr2:.6f} 绝对偏差超容差 {LIVE_R2_ABS_TOL}"
            )
        ss, ls = float(sr["MAE技巧评分_vs持续法_pct"]), float(lr["MAE技巧评分_vs持续法_pct"])
        max_skill = max(max_skill, abs(ls - ss))
        if abs(ls - ss) > LIVE_SKILL_ABS_TOL_PP:
            errors.append(
                f"{code}.MAE技巧评分_vs持续法_pct: 实时 {ls:+.4f}% 与快照 {ss:+.4f}% 差值超容差 {LIVE_SKILL_ABS_TOL_PP} pp"
            )
        if int(lr["样本小时数"]) != int(sr["样本小时数"]):
            errors.append(f"{code}.样本小时数: {int(lr['样本小时数'])} != {int(sr['样本小时数'])}")

    live_md_rows = _summary_md_rows(summary_test)
    md_exact = live_md_rows == list(doc["formatted"]["summary_md_rows"])
    kpis_live = ui_kpi_strings_from_summary(summary_test)
    saved_best = min(saved_records, key=lambda r: r["MAE后处理_kW"])
    saved_kpis = [
        f"{float(saved_best['MAE后处理_kW']):.2f} kW",
        f"{float(saved_best['RMSE后处理_kW']):.2f} kW",
        f"{float(saved_best['MAE技巧评分_vs持续法_pct']):+.2f}%",
        f"{int(saved_best['样本小时数']):,} h",
    ]
    kpis_exact = kpis_live == saved_kpis
    return {
        "ok": not errors,
        "errors": errors,
        "max_mae_rmse_rel_diff": max_rel,
        "max_r2_abs_diff": max_r2,
        "max_skill_abs_diff_pp": max_skill,
        "markdown_rows_exact_match": md_exact,
        "ui_kpis_live": kpis_live,
        "ui_kpis_exact_match_snapshot": kpis_exact,
    }


def generate() -> dict:
    """Run default Mode A benchmark + Mode B post-hoc ablation and export PNGs and JSON."""
    setup_cjk_font()
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    nwp_df, nwp_meta = load_nwp_forecast(verify_hash=True)
    era5_df, era5_meta = load_public_weather(verify_hash=True)
    phys = PhysicsParams()
    params = ModelParams()

    ds = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)
    res_a = run_benchmark(ds, phys, params, feature_mode=FEATURE_MODE_NWP)
    res_b = run_benchmark(ds, phys, params, feature_mode=FEATURE_MODE_POSTHOC)

    figs = [
        (
            PNG_FILES[0],
            fig_typical_days_forecast(ds, res_a["masks"]["test"], res_a["pred_post"], phys.ac_capacity_kw),
        ),
        (PNG_FILES[1], fig_metrics_comparison(res_a["summary_test"])),
        (
            PNG_FILES[2],
            fig_feature_importance(res_a["feature_importance"], top_n=10, perm_repeats=params.perm_repeats),
        ),
        (PNG_FILES[3], fig_error_analysis(res_a["by_weather"], res_a["by_season"])),
    ]
    try:
        for fname, fig in figs:
            fig.savefig(IMAGES_DIR / fname, dpi=150, bbox_inches="tight", facecolor="white")
    finally:
        for _, fig in figs:
            plt.close(fig)

    energy_by_year = (ds.groupby(ds["timestamp"].dt.year)["y_true_kw"].sum() / 1000.0).to_dict()
    specific_yield_2024 = float(energy_by_year[2024] * 1000.0 / phys.capacity_kwp)
    rep_days = select_representative_days(ds, res_a["masks"]["test"])
    splits_df = split_summary(ds, res_a["masks"])
    s = res_a["summary_test"].set_index("模型代码")
    top5 = res_a["feature_importance"].head(5)

    summary_rows = _summary_md_rows(res_a["summary_test"])
    posthoc_rows = _summary_md_rows(res_b["summary_test"])
    weather_rows = _weather_md_rows(res_a["by_weather"])
    season_rows = _season_md_rows(res_a["by_season"])
    top5_rows = [
        f"| {i + 1} | {row['特征中文名']} | {row['Ridge重要度']:.2f} | {row['随机森林重要度']:.2f} | {row['HGB重要度']:.2f} |"
        for i, (_, row) in enumerate(top5.iterrows())
    ]
    energy_str = f"{energy_by_year[2024]:.2f} MWh（2024 年对应比发电量约 {specific_yield_2024:.1f} kWh/kWp）"

    check_strings = (
        summary_rows
        + posthoc_rows
        + weather_rows
        + season_rows
        + top5_rows
        + [
            energy_str,
            f"{rep_days['clear_day']}",
            f"{rep_days['overcast_day']}",
            f"{s.loc['ridge', 'MAE下降_pct']:.2f}%",
            f"{s.loc['ridge', 'MAE原始_kW']:.2f} kW",
            f"{s.loc['persistence', 'MAE后处理_kW']:.2f} kW",
            f"训练 {splits_df.loc[0, '样本小时数']:,} 小时、验证 {splits_df.loc[1, '样本小时数']:,} 小时、测试 {splits_df.loc[2, '样本小时数']:,} 小时",
        ]
    )

    raw_payload = {
        "feature_mode_default": FEATURE_MODE_NWP,
        "feature_mode_ablation": FEATURE_MODE_POSTHOC,
        "physics_params": asdict(phys),
        "model_params": asdict(params),
        "splits": {
            "train": int(res_a["masks"]["train"].sum()),
            "val": int(res_a["masks"]["val"].sum()),
            "test": int(res_a["masks"]["test"].sum()),
        },
        "reference_energy_mwh_by_year": {str(k): float(v) for k, v in energy_by_year.items()},
        "specific_yield_2024_kwh_per_kwp": specific_yield_2024,
        "summary_test_nwp": json.loads(res_a["summary_test"].to_json(orient="records")),
        "summary_test_posthoc": json.loads(res_b["summary_test"].to_json(orient="records")),
        "by_weather_nwp": json.loads(res_a["by_weather"].to_json(orient="records")),
        "by_season_nwp": json.loads(res_a["by_season"].to_json(orient="records")),
        "feature_importance_top10": json.loads(
            res_a["feature_importance"].head(10).to_json(orient="records")
        ),
        "representative_days": rep_days,
        "nwp_csv_sha256": nwp_meta["csv_sha256"],
        "era5_csv_sha256": era5_meta["csv_sha256"],
    }
    formatted_payload = {
        "summary_md_rows": summary_rows,
        "posthoc_md_rows": posthoc_rows,
        "weather_md_rows": weather_rows,
        "season_md_rows": season_rows,
        "top5_md_rows": top5_rows,
        "ridge_mae_drop_pct": f"{s.loc['ridge', 'MAE下降_pct']:.2f}%",
        "rf_mae_skill_pct": f"{s.loc['random_forest', 'MAE技巧评分_vs持续法_pct']:+.2f}%",
        "energy_2024_text": energy_str,
    }
    doc = {
        "generated_by": "scripts/export_readme_figures.py (deterministic from bundled public CSVs)",
        "data_attribution": "Weather data by Open-Meteo.com (CC BY 4.0; free non-commercial API terms)",
        "raw": raw_payload,
        "formatted": formatted_payload,
        "check_strings": check_strings,
        "png_files": PNG_FILES,
        "environment": _collect_environment(),
    }
    JSON_PATH.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return doc


def check(*, live_benchmark: bool = True) -> int:
    """Verify JSON, PNGs and README strings; optionally reconcile live Mode A metrics vs snapshot.

    ``live_benchmark=True`` (default, used by CI) re-trains default Mode A on this machine and
    compares numeric MAE/RMSE/R2/skill/sample-count against ``benchmark_results.json`` within
    explicit cross-compiler tolerances, rather than pretending MSVC and GCC float tails are bitwise equal.
    """
    if not JSON_PATH.exists():
        print(f"[FAIL] Missing {JSON_PATH} — run scripts/export_readme_figures.py first.")
        return 1
    doc = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    errors: list[str] = []
    for fname in doc["png_files"]:
        p = IMAGES_DIR / fname
        if not p.exists() or p.stat().st_size < 5000:
            errors.append(f"Missing or suspiciously small PNG: {p}")
        if f"docs/images/{fname}" not in README_PATH.read_text(encoding="utf-8"):
            errors.append(f"README does not embed image: docs/images/{fname}")
    readme_text = README_PATH.read_text(encoding="utf-8")
    for s in doc["check_strings"]:
        if s not in readme_text:
            errors.append(f"README missing required metric string: {s!r}")
    if errors:
        for e in errors:
            print("[FAIL]", e)
        return 1
    print(
        f"[OK] benchmark_results.json verified; {len(doc['png_files'])} PNGs present; "
        f"{len(doc['check_strings'])} metric strings match README exactly."
    )
    if live_benchmark:
        summary_live = compute_live_mode_a_summary()
        rec = reconcile_live_with_snapshot(doc, summary_live)
        if not rec["ok"]:
            for e in rec["errors"]:
                print("[FAIL]", e)
            return 1
        print(
            f"[OK] Live Mode A benchmark reconciled with snapshot within cross-compiler tolerances: "
            f"max MAE/RMSE rel diff={rec['max_mae_rmse_rel_diff']:.4%} (tol {LIVE_REL_TOL:.1%}), "
            f"max R2 abs diff={rec['max_r2_abs_diff']:.6f} (tol {LIVE_R2_ABS_TOL}), "
            f"max skill diff={rec['max_skill_abs_diff_pp']:.4f} pp (tol {LIVE_SKILL_ABS_TOL_PP} pp); "
            f"markdown_rows_exact={rec['markdown_rows_exact_match']}; "
            f"live UI KPIs={rec['ui_kpis_live']} (snapshot strings exact={rec['ui_kpis_exact_match_snapshot']})"
        )
    else:
        print("[OK] Static-only check passed (--no-live-benchmark; live model not re-run).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Export README figures and verified benchmark JSON.")
    parser.add_argument(
        "--check", action="store_true", help="Check README/JSON/PNGs and reconcile live Mode A benchmark."
    )
    parser.add_argument(
        "--no-live-benchmark",
        action="store_true",
        help="With --check, skip live model retraining (static README/JSON/PNG check only).",
    )
    args = parser.parse_args()
    if args.check:
        return check(live_benchmark=not args.no_live_benchmark)
    doc = generate()
    rc = check(live_benchmark=True)
    print("\n=== Mode A (day-ahead NWP) summary Markdown rows ===")
    for r in doc["formatted"]["summary_md_rows"]:
        print(r)
    print("\n=== Mode B (post-hoc irradiance) ablation rows ===")
    for r in doc["formatted"]["posthoc_md_rows"]:
        print(r)
    print("\n=== Weather rows ===")
    for r in doc["formatted"]["weather_md_rows"]:
        print(r)
    print("\n=== Season rows ===")
    for r in doc["formatted"]["season_md_rows"]:
        print(r)
    print("\n=== Top5 feature rows ===")
    for r in doc["formatted"]["top5_md_rows"]:
        print(r)
    print("\nRepresentative days:", doc["raw"]["representative_days"])
    print("2024 energy text:", doc["formatted"]["energy_2024_text"])
    print(
        "Ridge MAE drop %:",
        doc["formatted"]["ridge_mae_drop_pct"],
        "RF skill:",
        doc["formatted"]["rf_mae_skill_pct"],
    )
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
