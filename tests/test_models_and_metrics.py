"""Metrics hand-calculation, model skill, determinism and error decomposition tests."""

from __future__ import annotations

import numpy as np
import pytest

from pv_forecast.config import (
    FEATURE_COLUMNS_NWP,
    FEATURE_MODE_NWP,
    FEATURE_MODE_POSTHOC,
    MODEL_ORDER,
    WEATHER_ORDER,
)
from pv_forecast.models import (
    STAGE_POST,
    STAGE_RAW,
    compute_feature_importance,
    error_decomposition,
    fit_ml_models,
    predict_ml_models,
    regression_metrics,
    run_benchmark,
    season_label,
    skill_score_percent,
    summary_metrics_wide,
    weather_condition_label,
)
from pv_forecast.physics import apply_physical_postprocess


def test_regression_metrics_exact_handcalc():
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 37.0])
    m = regression_metrics(y_true, y_pred, capacity_ac_kw=100.0)
    assert m["mae_kw"] == pytest.approx(2.5, rel=1e-12)
    assert m["rmse_kw"] == pytest.approx(np.sqrt(6.5), rel=1e-12)
    assert m["r2"] == pytest.approx(0.948, rel=1e-12)
    assert m["nmae_pct"] == pytest.approx(2.5, rel=1e-12)
    assert m["nrmse_pct"] == pytest.approx(np.sqrt(6.5), rel=1e-12)
    assert m["bias_kw"] == pytest.approx(0.0, abs=1e-12)
    assert m["n_samples"] == 4


def test_regression_metrics_zero_variance_and_nan_mask():
    m = regression_metrics(np.array([5.0, 5.0, 5.0]), np.array([4.0, 5.0, 6.0]), 100.0)
    assert np.isnan(m["r2"])
    assert m["mae_kw"] == pytest.approx(2.0 / 3.0)
    m2 = regression_metrics(np.array([1.0, np.nan, 3.0]), np.array([1.0, 10.0, 5.0]), 10.0)
    assert m2["n_samples"] == 2
    assert m2["mae_kw"] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        regression_metrics(np.array([np.nan]), np.array([1.0]), 10.0)


def test_skill_score_and_weather_season_boundaries():
    assert skill_score_percent(3.0, 4.0) == pytest.approx(25.0)
    assert skill_score_percent(5.0, 4.0) == pytest.approx(-25.0)
    assert skill_score_percent(1.0, 0.0) == 0.0
    assert [season_label(m) for m in (1, 3, 6, 9, 12)] == ["冬季", "春季", "夏季", "秋季", "冬季"]
    assert weather_condition_label(29.9) == WEATHER_ORDER[0]
    assert weather_condition_label(30.0) == WEATHER_ORDER[1]
    assert weather_condition_label(69.9) == WEATHER_ORDER[1]
    assert weather_condition_label(70.0) == WEATHER_ORDER[2]


def test_scaler_fit_on_train_only_no_leakage(dataset, masks, fast_model_params):
    cols = FEATURE_COLUMNS_NWP
    X = dataset[cols].reset_index(drop=True)
    y = dataset["y_true_kw"].to_numpy()
    models = fit_ml_models(X.loc[masks["train"]], y[masks["train"]], fast_model_params, cols)
    scaler_mean = models["ridge"].named_steps["scaler"].mean_
    np.testing.assert_allclose(scaler_mean, X.loc[masks["train"]].mean(axis=0).to_numpy(), atol=1e-10)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(scaler_mean, X.mean(axis=0).to_numpy(), atol=1e-6)


def test_models_deterministic_reproducible_and_postprocess_never_worse(
    dataset, masks, fast_model_params, phys
):
    cols = FEATURE_COLUMNS_NWP
    X = dataset[cols].reset_index(drop=True)
    y = dataset["y_true_kw"].to_numpy()
    models_a = fit_ml_models(X.loc[masks["train"]], y[masks["train"]], fast_model_params, cols)
    models_b = fit_ml_models(X.loc[masks["train"]], y[masks["train"]], fast_model_params, cols)
    raw_a = predict_ml_models(models_a, X.loc[masks["test"]], cols)
    raw_b = predict_ml_models(models_b, X.loc[masks["test"]], cols)
    for k in models_a:
        np.testing.assert_array_equal(raw_a[k], raw_b[k], err_msg=f"{k} 两次相同种子训练预测不一致")

    t_mask = masks["test"]
    is_night_t = dataset.loc[t_mask, "is_night"].to_numpy()
    y_t = y[t_mask]
    for key in ("ridge", "random_forest", "hgb"):
        m_raw = regression_metrics(y_t, raw_a[key], phys.ac_capacity_kw)
        post = apply_physical_postprocess(raw_a[key], is_night_t, phys.ac_capacity_kw)
        m_post = regression_metrics(y_t, post, phys.ac_capacity_kw)
        assert m_post["mae_kw"] <= m_raw["mae_kw"] + 1e-9
        assert m_post["rmse_kw"] <= m_raw["rmse_kw"] + 1e-9
        assert m_post["r2"] > 0.5


def test_persistence_sanity_on_public_data(dataset, masks, phys):
    t_mask = masks["test"]
    y_t = dataset.loc[t_mask, "y_true_kw"].to_numpy()
    lag_t = dataset.loc[t_mask, "power_lag_24"].to_numpy()
    m = regression_metrics(y_t, lag_t, phys.ac_capacity_kw)
    assert np.isfinite(m["r2"]) and m["mae_kw"] > 0 and m["rmse_kw"] > m["mae_kw"]


def test_run_benchmark_modes_and_summary_reconciliation(dataset, phys, fast_model_params):
    """run_benchmark(NWP) and run_benchmark(POSTHOC) produce reconcilable metrics and skill scores."""
    res_nwp = run_benchmark(dataset, phys, fast_model_params, feature_mode=FEATURE_MODE_NWP)
    res_post = run_benchmark(dataset, phys, fast_model_params, feature_mode=FEATURE_MODE_POSTHOC)
    assert res_nwp["feature_columns"] == FEATURE_COLUMNS_NWP
    assert len(res_nwp["feature_columns"]) == 10
    assert len(res_post["feature_columns"]) == 14
    for res in (res_nwp, res_post):
        s = res["summary_test"]
        assert len(s) == 4
        assert s["样本小时数"].tolist() == [8784, 8784, 8784, 8784]
        # Reconcile skill score formula directly from columns.
        row_rf = s[s["模型代码"] == "random_forest"].iloc[0]
        base_mae = float(s[s["模型代码"] == "persistence"]["MAE后处理_kW"].iloc[0])
        expected_ss = (1.0 - row_rf["MAE后处理_kW"] / base_mae) * 100.0
        assert row_rf["MAE技巧评分_vs持续法_pct"] == pytest.approx(expected_ss, rel=1e-12)
        # Long-format table and wide summary agree exactly.
        wide_check = summary_metrics_wide(res["metrics_long"], "test")
        assert wide_check["MAE后处理_kW"].round(10).tolist() == s["MAE后处理_kW"].round(10).tolist()
    # Best tree models must beat persistence on MAE in day-ahead mode (real predictive signal).
    rf_ss = float(
        res_nwp["summary_test"]
        .loc[res_nwp["summary_test"]["模型代码"] == "random_forest", "MAE技巧评分_vs持续法_pct"]
        .iloc[0]
    )
    assert rf_ss > 20.0


def test_error_decomposition_partitions_test_samples_consistently(dataset, masks, fast_model_params, phys):
    cols = FEATURE_COLUMNS_NWP
    X = dataset[cols].reset_index(drop=True)
    y = dataset["y_true_kw"].to_numpy()
    models = fit_ml_models(X.loc[masks["train"]], y[masks["train"]], fast_model_params, cols)
    raw_ml = predict_ml_models(models, X, cols)
    raw = {"persistence": dataset["power_lag_24"].to_numpy(), **raw_ml}
    post = {
        k: apply_physical_postprocess(v, dataset["is_night"].to_numpy(), phys.ac_capacity_kw)
        for k, v in raw.items()
    }
    err = error_decomposition(dataset, masks["test"], post, phys)
    n_test = int(masks["test"].sum())
    for key in MODEL_ORDER:
        sub = err["by_season"][err["by_season"]["模型代码"] == key]
        assert int(sub["样本小时数"].sum()) == n_test
    n_day = int((masks["test"] & ~dataset["is_night"].to_numpy()).sum())
    assert set(err["by_weather"]["天气类型"].unique()).issubset(set(WEATHER_ORDER))
    for key in MODEL_ORDER:
        sub = err["by_weather"][err["by_weather"]["模型代码"] == key]
        assert int(sub["样本小时数"].sum()) == n_day
        sub_obs = err["by_weather_obs"][err["by_weather_obs"]["模型代码"] == key]
        assert int(sub_obs["样本小时数"].sum()) == n_day
    assert STAGE_RAW != STAGE_POST


def test_permutation_importance_shape_and_alignment(dataset, masks, fast_model_params):
    cols = FEATURE_COLUMNS_NWP
    X = dataset[cols].reset_index(drop=True)
    y = dataset["y_true_kw"].to_numpy()
    models = fit_ml_models(X.loc[masks["train"]], y[masks["train"]], fast_model_params, cols)
    fi = compute_feature_importance(models, X.loc[masks["test"]], y[masks["test"]], fast_model_params, cols)
    assert len(fi) == len(cols)
    assert set(fi["特征"]) == set(cols)
    assert fi["特征中文名"].map(lambda s: isinstance(s, str) and len(s) >= 2).all()
    assert fi["三模型平均重要度"].is_monotonic_decreasing
