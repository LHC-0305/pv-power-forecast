"""Example 2: simulate user CSV upload workflow (clean -> predict with pretrained model -> reconcile).

Demonstrates two strict rules:
1) Uploading weather-only CSV (no power label) produces predicted power WITHOUT fabricating metrics.
2) Uploading the bundled example template (which carries power_kw labels) reproduces the exact core
   model predictions on identical finite samples.

Run from repository root:
    python examples/upload_predict_demo.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from pv_forecast.config import FEATURE_COLUMNS_NWP, ModelParams, PhysicsParams  # noqa: E402
from pv_forecast.data import (  # noqa: E402
    build_upload_template_df,
    load_nwp_forecast,
    load_public_weather,
    normalize_uploaded_weather,
    prepare_forecast_dataset,
)
from pv_forecast.models import (  # noqa: E402
    build_postprocessed_all,
    fit_ml_models,
    predict_ml_models,
    regression_metrics,
)
from pv_forecast.reporting import to_csv_bytes  # noqa: E402


def main() -> None:
    """Train on pre-2024 public history, then predict on June 2024 upload without refitting."""
    nwp_df, _ = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    phys = PhysicsParams()
    params = ModelParams()

    ds_pub = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)
    ts = pd.DatetimeIndex(ds_pub["timestamp"])
    # Use exact first 80% of pre-2024 pool so this matches split_time_series training segment (14,016 h).
    n_train = int(((ts < pd.Timestamp("2024-01-01")).sum()) * 0.8)
    train_idx = np.where(ts < pd.Timestamp("2024-01-01"))[0][:n_train]
    train_mask_exact = np.zeros(len(ds_pub), dtype=bool)
    train_mask_exact[train_idx] = True
    assert ts[train_mask_exact].max() < ts[~train_mask_exact].min()  # strict chronological boundary

    models = fit_ml_models(
        ds_pub.loc[train_mask_exact, FEATURE_COLUMNS_NWP],
        ds_pub.loc[train_mask_exact, "y_true_kw"].to_numpy(),
        params,
        FEATURE_COLUMNS_NWP,
    )

    # Scenario A: weather-only CSV (strip power/irradiance columns from template).
    tdf = build_upload_template_df(nwp_df, era5_df, phys, start_date="2024-06-01", hours=720)
    weather_only = tdf[
        ["timestamp", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "cloudcover"]
    ]
    clean_a, info_a = normalize_uploaded_weather(weather_only)
    ds_a = prepare_forecast_dataset(clean_a, phys)
    raw_ml_a = predict_ml_models(models, ds_a[FEATURE_COLUMNS_NWP], FEATURE_COLUMNS_NWP)
    post_a = build_postprocessed_all(
        {"persistence": ds_a["power_lag_24"].to_numpy(), **raw_ml_a},
        ds_a["is_night"].to_numpy(),
        phys.ac_capacity_kw,
    )
    assert ds_a["y_true_kw"].isna().all()  # no ground truth exists -> never fabricate error metrics!
    print(f"场景 A（纯气象无真值，共 {info_a['rows']} 行）：只输出预测功率，不计算误差指标。")
    print(
        "  随机森林后处理功率范围：",
        round(float(post_a["random_forest"].min()), 2),
        "~",
        round(float(post_a["random_forest"].max()), 2),
        "kW",
    )

    # Scenario B: full template with power_kw labels -> predictions must match public pretrained model.
    clean_b, info_b = normalize_uploaded_weather(pd.read_csv(io.BytesIO(to_csv_bytes(tdf))))
    ds_b = prepare_forecast_dataset(clean_b, phys, obs_weather=None, power_kw=clean_b["power_kw"].to_numpy())
    raw_ml_b = predict_ml_models(models, ds_b[FEATURE_COLUMNS_NWP], FEATURE_COLUMNS_NWP)
    raw_all_b = {"persistence": ds_b["power_lag_24"].to_numpy(), **raw_ml_b}
    post_b = build_postprocessed_all(raw_all_b, ds_b["is_night"].to_numpy(), phys.ac_capacity_kw)

    pub_june_idx = np.where((ds_pub["timestamp"] >= "2024-06-01") & (ds_pub["timestamp"] < "2024-07-01"))[0]
    raw_ml_pub = predict_ml_models(models, ds_pub.loc[pub_june_idx, FEATURE_COLUMNS_NWP], FEATURE_COLUMNS_NWP)
    pub_post = build_postprocessed_all(
        {"persistence": ds_pub["power_lag_24"].to_numpy()[pub_june_idx], **raw_ml_pub},
        ds_pub["is_night"].to_numpy()[pub_june_idx],
        phys.ac_capacity_kw,
    )
    for k in ("persistence", "ridge", "random_forest", "hgb"):
        fin = np.isfinite(post_b[k])
        assert np.allclose(post_b[k][fin], pub_post[k][fin], rtol=0.0, atol=1e-10), f"{k} mismatch"
        m = regression_metrics(ds_b["y_true_kw"].to_numpy()[fin], post_b[k][fin], phys.ac_capacity_kw)
        print(
            f"场景 B 模型 {k:14s}：n={m['n_samples']}，MAE={m['mae_kw']:.4f} kW，RMSE={m['rmse_kw']:.4f} kW，R²={m['r2']:.4f}"
        )

    out_dir = REPO_ROOT / "examples" / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "upload_predict_demo_predictions.csv"
    out_csv.write_bytes(
        to_csv_bytes(
            pd.DataFrame(
                {
                    "timestamp": ds_b["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "power_true_kw": ds_b["y_true_kw"],
                    "rf_pred_kw": post_b["random_forest"],
                    "hgb_pred_kw": post_b["hgb"],
                }
            )
        )
    )
    print(f"对账断言全部通过（<1e-10 误差）；结果已保存：{out_csv}")


if __name__ == "__main__":
    main()
