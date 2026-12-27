"""Model training, evaluation metrics, physical post-processing comparison and error decomposition."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pv_forecast.config import (
    CLEAR_COVER_MAX_PCT,
    FEATURE_LABELS_CN_NWP,
    FEATURE_MODE_NWP,
    FEATURE_MODE_POSTHOC,
    ML_MODEL_KEYS,
    MODEL_LABELS,
    MODEL_ORDER,
    OVERCAST_COVER_MIN_PCT,
    SEASON_ORDER,
    WEATHER_ORDER,
    ModelParams,
    PhysicsParams,
    feature_columns_for_mode,
)
from pv_forecast.data import split_time_series
from pv_forecast.physics import apply_physical_postprocess

STAGE_RAW = "原始输出（无后处理）"
STAGE_POST = "物理后处理（夜间置零+非负+上限）"
POSTHOC_SCOPE = "当期云量分组（事后复盘口径）"
FC_SCOPE = "预报云量分组（预测前已知）"


def regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, capacity_ac_kw: float
) -> dict[str, float | int]:
    """Compute MAE (kW), RMSE (kW), R², nMAE/nRMSE (% of AC capacity), bias (kW) on finite pairs.

    Formulas (pairwise complete observations, mask = finite(y_true) & finite(y_pred)):
        MAE  = mean(|y_true - y_pred|)
        RMSE = sqrt(mean((y_true - y_pred)^2))
        R²   = 1 - sum((y_true - y_pred)^2) / sum((y_true - mean(y_true))^2)
        nMAE (%)  = MAE / capacity_ac_kw * 100
        nRMSE (%) = RMSE / capacity_ac_kw * 100
        bias = mean(y_pred - y_true)  (positive means over-forecast)
    nMAE/nRMSE use AC rated capacity normalization (explicit formula, never mixed with mean-power norm).
    """
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if t.shape != p.shape:
        raise ValueError("y_true 与 y_pred 形状不一致。")
    mask = np.isfinite(t) & np.isfinite(p)
    n = int(mask.sum())
    if n == 0:
        raise ValueError("有效评估样本数为 0（检查功率列或持续法滞后缺失）。")
    tv, pv = t[mask], p[mask]
    err = pv - tv
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err**2))
    rmse = float(np.sqrt(mse))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((tv - np.mean(tv)) ** 2))
    r2 = float("nan") if ss_tot <= 0.0 else 1.0 - ss_res / ss_tot
    return {
        "n_samples": n,
        "mae_kw": mae,
        "rmse_kw": rmse,
        "r2": r2,
        "nmae_pct": mae / capacity_ac_kw * 100.0,
        "nrmse_pct": rmse / capacity_ac_kw * 100.0,
        "bias_kw": float(np.mean(err)),
    }


def fit_ml_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    params: ModelParams,
    feature_columns: Sequence[str],
) -> dict[str, object]:
    """Fit Ridge, RandomForest and HistGradientBoosting on training rows only.

    Ridge uses StandardScaler inside a Pipeline (fit on train only -> no scaler leakage).
    HGB uses fixed max_iter with early_stopping=False for deterministic tree count.
    All fits run inside threadpool_limits(2) to avoid CPU oversubscription.
    """
    cols = list(feature_columns)
    X = pd.DataFrame(X_train)[cols]
    y = np.asarray(y_train, dtype=float)
    if X.isna().any().any() or not np.all(np.isfinite(y)):
        raise ValueError("训练特征或目标含 NaN/Inf，请先清洗数据。")
    models: dict[str, object] = {
        "ridge": Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=params.ridge_alpha))]),
        "random_forest": RandomForestRegressor(
            n_estimators=params.rf_n_estimators,
            max_depth=params.rf_max_depth,
            min_samples_leaf=params.rf_min_samples_leaf,
            random_state=params.random_seed,
            n_jobs=params.n_jobs,
        ),
        "hgb": HistGradientBoostingRegressor(
            max_iter=params.hgb_max_iter,
            learning_rate=params.hgb_learning_rate,
            max_leaf_nodes=params.hgb_max_leaf_nodes,
            early_stopping=False,
            random_state=params.random_seed,
        ),
    }
    with threadpool_limits(limits=2):
        for key in ML_MODEL_KEYS:
            models[key].fit(X, y)
    return models


def predict_ml_models(
    models: Mapping[str, object],
    X: pd.DataFrame,
    feature_columns: Sequence[str],
) -> dict[str, np.ndarray]:
    """Predict raw power with fitted ML models using exact feature column ordering."""
    cols = list(feature_columns)
    Xf = pd.DataFrame(X)[cols]
    if Xf.isna().any().any():
        raise ValueError("预测特征含缺失值 NaN。")
    out: dict[str, np.ndarray] = {}
    with threadpool_limits(limits=2):
        for key in ML_MODEL_KEYS:
            out[key] = np.asarray(models[key].predict(Xf), dtype=float)
    return out


def build_postprocessed_all(
    raw_preds: Mapping[str, np.ndarray],
    is_night: np.ndarray,
    capacity_ac_kw: float,
) -> dict[str, np.ndarray]:
    """Apply physical post-processing to all four model prediction vectors."""
    return {key: apply_physical_postprocess(raw_preds[key], is_night, capacity_ac_kw) for key in MODEL_ORDER}


def metrics_table_long(
    dataset: pd.DataFrame,
    mask: np.ndarray,
    raw_preds: Mapping[str, np.ndarray],
    post_preds: Mapping[str, np.ndarray],
    phys: PhysicsParams,
    dataset_label: str,
) -> pd.DataFrame:
    """Build tidy long-format metrics table (models × raw/post stages) for a dataset subset."""
    rows = []
    y_true = dataset["y_true_kw"].to_numpy(dtype=float)
    for key in MODEL_ORDER:
        for stage, preds in ((STAGE_RAW, raw_preds), (STAGE_POST, post_preds)):
            m = regression_metrics(y_true[mask], preds[key][mask], phys.ac_capacity_kw)
            rows.append(
                {
                    "数据集": dataset_label,
                    "模型": MODEL_LABELS[key],
                    "模型代码": key,
                    "后处理口径": stage,
                    "样本小时数": int(m["n_samples"]),
                    "MAE_kW": m["mae_kw"],
                    "RMSE_kW": m["rmse_kw"],
                    "R2": m["r2"],
                    "nMAE_pct": m["nmae_pct"],
                    "nRMSE_pct": m["nrmse_pct"],
                    "平均偏差_kW": m["bias_kw"],
                }
            )
    return pd.DataFrame(rows)


def skill_score_percent(model_metric: float, baseline_metric: float) -> float:
    """WMO-style skill score in percent: (1 - model / baseline) * 100; positive = better than baseline."""
    if baseline_metric <= 0:
        return 0.0
    return float((1.0 - model_metric / baseline_metric) * 100.0)


def summary_metrics_wide(long_df: pd.DataFrame, dataset_label: str | None = None) -> pd.DataFrame:
    """Compact per-model summary table for README (post-processed + raw comparison)."""
    df = long_df if dataset_label is None else long_df[long_df["数据集"] == dataset_label]
    raw_sub = df[df["后处理口径"] == STAGE_RAW].set_index("模型代码")
    post_sub = df[df["后处理口径"] == STAGE_POST].set_index("模型代码")
    base_mae = float(post_sub.loc["persistence", "MAE_kW"])
    base_rmse = float(post_sub.loc["persistence", "RMSE_kW"])
    rows = []
    for key in MODEL_ORDER:
        r_raw, r_post = raw_sub.loc[key], post_sub.loc[key]
        mae_raw, mae_post = float(r_raw["MAE_kW"]), float(r_post["MAE_kW"])
        rmse_post = float(r_post["RMSE_kW"])
        rows.append(
            {
                "模型": MODEL_LABELS[key],
                "模型代码": key,
                "MAE原始_kW": mae_raw,
                "MAE后处理_kW": mae_post,
                "RMSE后处理_kW": rmse_post,
                "R2后处理": float(r_post["R2"]),
                "nRMSE后处理_pct": float(r_post["nRMSE_pct"]),
                "MAE下降_pct": float((mae_raw - mae_post) / mae_raw * 100.0) if mae_raw > 0 else 0.0,
                "MAE技巧评分_vs持续法_pct": skill_score_percent(mae_post, base_mae),
                "RMSE技巧评分_vs持续法_pct": skill_score_percent(rmse_post, base_rmse),
                "样本小时数": int(r_post["样本小时数"]),
            }
        )
    return pd.DataFrame(rows)


def season_label(month: int) -> str:
    """Map calendar month to meteorological season in Chinese."""
    if month in (3, 4, 5):
        return "春季"
    if month in (6, 7, 8):
        return "夏季"
    if month in (9, 10, 11):
        return "秋季"
    return "冬季"


def weather_condition_label(cloudcover_pct: float) -> str:
    """Classify sky condition by transparent cloud cover thresholds (30% / 70%)."""
    if cloudcover_pct < CLEAR_COVER_MAX_PCT:
        return WEATHER_ORDER[0]
    if cloudcover_pct < OVERCAST_COVER_MIN_PCT:
        return WEATHER_ORDER[1]
    return WEATHER_ORDER[2]


def _group_metrics_rows(
    dataset: pd.DataFrame,
    post_preds: Mapping[str, np.ndarray],
    group_values: np.ndarray,
    group_order: list[str],
    group_col_name: str,
    scope_note: str,
    phys: PhysicsParams,
) -> pd.DataFrame:
    rows = []
    y = dataset["y_true_kw"].to_numpy(dtype=float)
    for g in group_order:
        gmask = group_values == g
        n_g = int(gmask.sum())
        if n_g == 0:
            continue
        for key in MODEL_ORDER:
            m = regression_metrics(y[gmask], post_preds[key][gmask], phys.ac_capacity_kw)
            rows.append(
                {
                    "分组维度": group_col_name,
                    group_col_name: g,
                    "统计时段口径": scope_note,
                    "样本小时数": int(m["n_samples"]),
                    "模型": MODEL_LABELS[key],
                    "模型代码": key,
                    "MAE_kW": m["mae_kw"],
                    "RMSE_kW": m["rmse_kw"],
                    "R2": m["r2"],
                    "平均偏差_kW": m["bias_kw"],
                }
            )
    return pd.DataFrame(rows)


def error_decomposition(
    dataset: pd.DataFrame,
    test_mask: np.ndarray,
    post_preds: Mapping[str, np.ndarray],
    phys: PhysicsParams,
) -> dict[str, pd.DataFrame]:
    """Compute error breakdown on test set: season (all hours), weather type (daytime) & daytime overall.

    Weather tables use a tidy column ``天气类型`` so plots/README reference one schema, plus
    ``统计时段口径`` records whether grouping used day-ahead forecast cloud cover or observed cloud cover.
    """
    sub = dataset.loc[test_mask].reset_index(drop=True)
    sub_post = {k: np.asarray(v)[test_mask] for k, v in post_preds.items()}
    months = pd.DatetimeIndex(sub["timestamp"]).month.to_numpy()
    season_vals = np.array([season_label(int(m)) for m in months])
    by_season = _group_metrics_rows(
        sub, sub_post, season_vals, SEASON_ORDER, "季节", "全部小时（含夜间）", phys
    )

    day_mask = ~sub["is_night"].to_numpy(dtype=bool)
    day_ds = sub.loc[day_mask].reset_index(drop=True)
    day_post = {k: v[day_mask] for k, v in sub_post.items()}

    # Day-ahead forecast cloud cover grouping (known in advance -> operational risk grouping).
    fc_cc = day_ds["fc_cloudcover"].to_numpy(dtype=float)
    fc_cond = np.array([weather_condition_label(float(c)) for c in fc_cc])
    by_weather_fc = _group_metrics_rows(day_ds, day_post, fc_cond, WEATHER_ORDER, "天气类型", FC_SCOPE, phys)

    # Observed/actual cloud cover grouping (post-event diagnostic of NWP cloud misses).
    obs_cc = day_ds["obs_cloudcover"].to_numpy(dtype=float)
    if np.all(np.isfinite(obs_cc)):
        oc_cond = np.array([weather_condition_label(float(c)) for c in obs_cc])
        by_weather_obs = _group_metrics_rows(
            day_ds, day_post, oc_cond, WEATHER_ORDER, "天气类型", POSTHOC_SCOPE, phys
        )
    else:
        by_weather_obs = by_weather_fc.copy()

    day_overall = _group_metrics_rows(
        day_ds,
        day_post,
        np.array(["白天合计"] * len(day_ds)),
        ["白天合计"],
        "时段合计",
        "仅白天时段（太阳高度角 > 0°）",
        phys,
    )
    return {
        "by_season": by_season,
        "by_weather": by_weather_fc,
        "by_weather_obs": by_weather_obs,
        "daytime_overall": day_overall,
    }


def compute_feature_importance(
    models: Mapping[str, object],
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    params: ModelParams,
    feature_columns: Sequence[str],
) -> pd.DataFrame:
    """Unified permutation importance (MAE increase in kW when permuting a feature) for 3 ML models.

    Computed on a fixed-seed random subsample of at most ``perm_sample_size`` test rows,
    ``perm_repeats`` shuffles per feature, scoring on model RAW predictions (pre-postprocessing).
    """
    cols = list(feature_columns)
    Xf = pd.DataFrame(X_test)[cols]
    y = np.asarray(y_test, dtype=float)
    rng = np.random.default_rng(params.random_seed)
    n_sub = min(int(params.perm_sample_size), len(Xf))
    idx = rng.choice(len(Xf), size=n_sub, replace=False)
    idx_sorted = np.sort(idx)
    X_sub = Xf.iloc[idx_sorted].reset_index(drop=True)
    y_sub = y[idx_sorted]

    importances: dict[str, np.ndarray] = {}
    with threadpool_limits(limits=2):
        for key in ML_MODEL_KEYS:
            r = permutation_importance(
                models[key],
                X_sub,
                y_sub,
                scoring="neg_mean_absolute_error",
                n_repeats=params.perm_repeats,
                random_state=params.random_seed,
            )
            importances[key] = np.asarray(r.importances_mean, dtype=float)

    df = pd.DataFrame(
        {
            "特征": cols,
            "特征中文名": [FEATURE_LABELS_CN_NWP.get(c, c) for c in cols],
            "Ridge重要度": importances["ridge"],
            "随机森林重要度": importances["random_forest"],
            "HGB重要度": importances["hgb"],
        }
    )
    df["三模型平均重要度"] = df[["Ridge重要度", "随机森林重要度", "HGB重要度"]].mean(axis=1)
    return df.sort_values("三模型平均重要度", ascending=False).reset_index(drop=True)


def run_benchmark(
    dataset: pd.DataFrame,
    phys: PhysicsParams,
    params: ModelParams,
    train_ratio: float = 0.8,
    feature_mode: str = FEATURE_MODE_NWP,
    masks_override: Mapping[str, np.ndarray] | None = None,
) -> dict:
    """End-to-end deterministic training and evaluation on chronological splits.

    Single source of truth called by Streamlit UI, examples, tests and
    ``scripts/export_readme_figures.py`` — guaranteeing README / code / chart consistency.
    Optional ``masks_override`` supplies precomputed train/val/test boolean masks (e.g. from
    ``split_uploaded_chronological`` for user CSVs that do not span 2022–2024).
    """
    feature_cols = feature_columns_for_mode(feature_mode)
    if feature_mode == FEATURE_MODE_POSTHOC and dataset["obs_ghi"].isna().any():
        raise ValueError("当期辐照后验模式需要数据中含当期 GHI/DNI/DHI 辐照列，当前数据集无辐照列。")

    if masks_override is not None:
        masks = {k: np.asarray(masks_override[k], dtype=bool) for k in ("train", "val", "test")}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            if (masks[a] & masks[b]).any():
                raise ValueError(f"自定义切分掩码重叠：{a} 与 {b}。")
        ts_all = pd.DatetimeIndex(dataset["timestamp"])
        if not (
            ts_all[masks["train"]].max() < ts_all[masks["val"]].min()
            and ts_all[masks["val"]].max() < ts_all[masks["test"]].min()
        ):
            raise ValueError("自定义切分必须满足严格时间顺序：train < val < test。")
    else:
        masks = split_time_series(dataset, train_ratio=train_ratio)
    X = dataset[feature_cols].reset_index(drop=True)
    y = dataset["y_true_kw"].to_numpy(dtype=float)
    train_mask, val_mask, test_mask = masks["train"], masks["val"], masks["test"]

    models = fit_ml_models(X.loc[train_mask], y[train_mask], params, feature_cols)
    ml_raw = predict_ml_models(models, X, feature_cols)
    raw_preds = {"persistence": dataset["power_lag_24"].to_numpy(dtype=float), **ml_raw}
    is_night = dataset["is_night"].to_numpy(dtype=bool)
    post_preds = build_postprocessed_all(raw_preds, is_night, phys.ac_capacity_kw)

    long_train = metrics_table_long(dataset, train_mask, raw_preds, post_preds, phys, "train")
    long_val = metrics_table_long(dataset, val_mask, raw_preds, post_preds, phys, "val")
    long_test = metrics_table_long(dataset, test_mask, raw_preds, post_preds, phys, "test")
    metrics_long = pd.concat([long_train, long_val, long_test], ignore_index=True)

    summary_val = summary_metrics_wide(metrics_long, "val")
    summary_test = summary_metrics_wide(metrics_long, "test")
    summary_train = summary_metrics_wide(metrics_long, "train")
    err = error_decomposition(dataset, test_mask, post_preds, phys)
    fi = compute_feature_importance(models, X.loc[test_mask], y[test_mask], params, feature_cols)

    test_ts = dataset.loc[test_mask, "timestamp"].reset_index(drop=True)
    test_y = y[test_mask]
    day_mask = test_mask & ~is_night
    overcast_mae = (
        err["by_weather"][err["by_weather"]["天气类型"] == WEATHER_ORDER[2]]
        .set_index("模型代码")["MAE_kW"]
        .to_dict()
    )
    sunny_mae = (
        err["by_weather"][err["by_weather"]["天气类型"] == WEATHER_ORDER[0]]
        .set_index("模型代码")["MAE_kW"]
        .to_dict()
    )

    return {
        "feature_mode": feature_mode,
        "feature_columns": feature_cols,
        "models": models,
        "masks": masks,
        "pred_raw": raw_preds,
        "pred_post": post_preds,
        "metrics_long": metrics_long,
        "summary_train": summary_train,
        "summary_val": summary_val,
        "summary_test": summary_test,
        "by_season": err["by_season"],
        "by_weather": err["by_weather"],
        "by_weather_obs": err["by_weather_obs"],
        "daytime_overall": err["daytime_overall"],
        "feature_importance": fi,
        "test_timestamp": test_ts,
        "test_y_true": test_y,
        "target_provenance": str(dataset["target_provenance"].iloc[0]),
        "is_reference_target": bool(dataset["is_reference_target"].iloc[0]),
        "sunny_mae": sunny_mae,
        "overcast_mae": overcast_mae,
        "daytime_mean_true_kw": float(dataset.loc[day_mask, "y_true_kw"].mean()),
    }
