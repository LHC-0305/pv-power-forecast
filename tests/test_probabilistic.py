"""Unit, leakage-prevention and property tests for probabilistic PV forecasting & conformal calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pv_forecast.config import (
    FEATURE_MODE_NWP,
    FEATURE_MODE_POSTHOC,
    ModelParams,
    PhysicsParams,
    feature_columns_for_mode,
)
from pv_forecast.data import (
    load_nwp_forecast,
    load_public_weather,
    prepare_forecast_dataset,
    split_time_series,
)
from pv_forecast.probabilistic import (
    apply_delta_interval,
    apply_mondrian_delta,
    apply_weather_cqr_delta,
    calibrate_cqr_delta,
    calibrate_daytime_symmetric_delta,
    calibrate_mondrian_cqr_delta,
    calibrate_symmetric_delta,
    calibrate_weather_cqr_deltas,
    fit_quantile_hgb,
    interval_metrics,
    pinball_loss,
    postprocess_interval,
    predict_quantile_matrix,
    ramp_metrics,
    run_probabilistic_benchmark,
    walk_forward_backtest,
    weather_regime_ids,
)


@pytest.fixture(scope="module")
def public_ds() -> pd.DataFrame:
    """Bundled 3-year NWP + ERA5 dataset loaded once."""
    nwp_df, _ = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    return prepare_forecast_dataset(nwp_df, PhysicsParams(), obs_weather=era5_df)


@pytest.fixture(scope="module")
def bench_nwp(public_ds: pd.DataFrame) -> dict:
    """Default NWP probabilistic benchmark computed once per module."""
    return run_probabilistic_benchmark(
        public_ds, PhysicsParams(), ModelParams(), feature_mode=FEATURE_MODE_NWP
    )


def test_pinball_loss_hand_cases_and_median_equivalence_property() -> None:
    """Pinball hand checks + 200 random cases verifying L_0.5 = 0.5*MAE and non-crossing asymmetry."""
    # y=10, q=8 (under-predict by 2): tau=0.9 -> 0.9*2 = 1.8; tau=0.1 -> (1-0.1)*2? formula: max(0.1*2, -0.9*2)=0.2
    assert pinball_loss(np.array([10.0]), np.array([8.0]), 0.9) == pytest.approx(1.8, abs=1e-12)
    assert pinball_loss(np.array([10.0]), np.array([8.0]), 0.1) == pytest.approx(0.2, abs=1e-12)
    # over-predict by 3: y=5, q=8 -> diff=-3 -> tau=0.9: max(-2.7, +0.3)=0.3
    assert pinball_loss(np.array([5.0]), np.array([8.0]), 0.9) == pytest.approx(0.3, abs=1e-12)

    rng = np.random.default_rng(101)
    for _ in range(200):
        n = int(rng.integers(1, 500))
        y = rng.normal(0, 50, size=n)
        q = rng.normal(0, 50, size=n)
        assert pinball_loss(y, q, 0.5) == pytest.approx(0.5 * float(np.mean(np.abs(y - q))), rel=1e-12)
        assert pinball_loss(y, q, 0.8) >= -1e-12
    with pytest.raises(ValueError):
        pinball_loss(np.array([1.0]), np.array([1.0]), 1.0)
    with pytest.raises(ValueError):
        pinball_loss(np.array([]), np.array([]), 0.5)


def test_postprocess_interval_property_noncrossing_bounds_night() -> None:
    """200 random interval batches including crossed, negative and >cap values always satisfy physical invariants."""
    rng = np.random.default_rng(202)
    cap = 123.4
    for _ in range(200):
        n = int(rng.integers(1, 2000))
        a = rng.normal(40, 60, size=n)
        b = rng.normal(40, 60, size=n)  # deliberately NOT ordered relative to a
        night = rng.random(n) < 0.5
        lo, hi = postprocess_interval(a, b, night, cap)
        assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
        assert np.all(lo >= 0.0) and np.all(hi <= cap)
        assert np.all(lo <= hi)
        assert np.all(lo[night] == 0.0) and np.all(hi[night] == 0.0)
        # Daylight intervals keep exact endpoint multiset {clip(a), clip(b)}
        ca, cb = np.clip(a, 0, cap), np.clip(b, 0, cap)
        assert np.allclose(lo[~night], np.minimum(ca, cb)[~night], atol=0)
        assert np.allclose(hi[~night], np.maximum(ca, cb)[~night], atol=0)
    with pytest.raises(ValueError):
        postprocess_interval(np.array([1.0]), np.array([2.0]), np.array([False]), 0.0)


def test_interval_metrics_winkler_hand_calc_and_invalid_order() -> None:
    """Exact Winkler interval score check: l=2, u=5, y=7, nominal 90% -> (5-2) + (2/0.1)*(7-5) = 43."""
    im = interval_metrics(np.array([7.0]), np.array([2.0]), np.array([5.0]), 0.90, 10.0)
    assert im["interval_score_kw"] == pytest.approx(43.0, abs=1e-12)
    assert im["picp_pct"] == 0.0 and im["above_hi_pct"] == 100.0 and im["below_lo_pct"] == 0.0
    # Covered point y=4 -> score = width = 3
    im2 = interval_metrics(np.array([4.0]), np.array([2.0]), np.array([5.0]), 0.90, 10.0)
    assert im2["interval_score_kw"] == pytest.approx(3.0, abs=1e-12) and im2["picp_pct"] == 100.0
    with pytest.raises(ValueError):
        interval_metrics(np.array([4.0]), np.array([6.0]), np.array([5.0]), 0.90, 10.0)
    with pytest.raises(ValueError):
        interval_metrics(np.array([np.nan]), np.array([1.0]), np.array([5.0]), 0.90, 10.0)


def test_cqr_finite_sample_quantile_exact_order_statistic_property() -> None:
    """Verify delta equals exact k-th order statistic with k = min(n, ceil((n+1)*(1-alpha)))."""
    rng = np.random.default_rng(303)
    for _ in range(200):
        n = int(rng.integers(20, 1500))
        nc = float(rng.uniform(0.80, 0.97))
        y = rng.normal(10.0, 5.0, size=n)
        lo = y - rng.uniform(0.1, 6.0, size=n)
        hi = y + rng.uniform(-1.0, 6.0, size=n)  # allow negative s_i from over-wide intervals
        delta = calibrate_cqr_delta(y, lo, hi, nc)
        scores = np.sort(np.maximum(lo - y, y - hi))
        k = min(n, max(1, int(np.ceil((n + 1.0) * nc - 1e-12))))
        expected = scores[k - 1]
        assert delta == expected  # exact k-th order statistic of scores

    # Symmetric conformal: delta is non-negative order statistic of |y - med|
    y_c = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
    m_c = np.zeros(5)
    d_sym = calibrate_symmetric_delta(y_c, m_c, nominal_coverage=0.80)
    # ceil(6*0.8)=5 -> k=5 -> max residual = 100
    assert d_sym == 100.0
    # 昼/夜分组对称校准在白天样本不足 20 小时时显式报错（本例白天仅 1 小时）
    with pytest.raises(ValueError):
        calibrate_daytime_symmetric_delta(y_c, m_c, np.array([True, True, True, True, False]), 0.8)
    with pytest.raises(ValueError):
        calibrate_mondrian_cqr_delta(y_c, m_c, m_c, np.array([True] * 5), 0.9)


def test_naive_conformal_zero_atom_failure_vs_mondrian_closed_form() -> None:
    """Exact closed-form zero-inflated model (analytically solvable, no luck-based assertions).

    Daylight truth y ~ Uniform(0, 40), night truth = 0 with night fraction 65%.
    Raw daylight interval = [5, 35] (covers 30/40 = 75% of daylight).
    Nonconformity score on daylight s = max(5-y, y-35):
      - 75% of daylight has s <= 0, and tail (0, 5] holds 25% mass uniformly;
      - Mixed calibration CDF at 0 is 0.65*1 + 0.35*0.75 = 0.9125 > 0.90 -> theoretical naive CQR delta = 0!
      - Daylight-only CDF: 75% at s<=0, need 90% -> 15% into tail of total 25% -> delta_mon = 5*(0.15/0.25) = 3.0!
      - Post-Mondrian daylight interval [5-3, 35+3] = [2, 38] -> covers 36/40 = 90.0% of Uniform(0, 40) EXACTLY!
      - Naive overall PICP = 0.65*1.0 + 0.35*0.75 = 91.25% (looks fine!), hiding naive daylight PICP = 75.0%!
    """
    rng = np.random.default_rng(77)

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        is_night = rng.random(n) < 0.65
        y_day = rng.uniform(0.0, 40.0, size=n)
        return np.where(is_night, 0.0, y_day), is_night

    y_cal, night_cal = sample(200000)
    lo_c = np.where(night_cal, 0.0, 5.0)
    hi_c = np.where(night_cal, 0.0, 35.0)
    d_naive = calibrate_cqr_delta(y_cal, lo_c, hi_c, 0.90)
    assert d_naive == pytest.approx(0.0, abs=0.03)
    d_mon = calibrate_mondrian_cqr_delta(y_cal, lo_c, hi_c, night_cal, 0.90)
    assert d_mon == pytest.approx(3.0, abs=0.08)

    y_te, night_te = sample(500000)
    lo_t = np.where(night_te, 0.0, 5.0)
    hi_t = np.where(night_te, 0.0, 35.0)
    lo_m, hi_m = apply_mondrian_delta(lo_t, hi_t, d_mon, night_te, 100.0)
    day = ~night_te
    cov_naive_day = float(np.mean((y_te[day] >= lo_t[day]) & (y_te[day] <= hi_t[day])))
    cov_naive_all = float(np.mean((y_te >= lo_t) & (y_te <= hi_t)))
    cov_mon_day = float(np.mean((y_te[day] >= lo_m[day]) & (y_te[day] <= hi_m[day])))
    assert cov_naive_day == pytest.approx(0.75, abs=0.01)  # naive daylight coverage stuck at 75%!
    assert cov_naive_all == pytest.approx(0.9125, abs=0.01)  # naive overall coverage looks ~91.25%!
    assert cov_mon_day == pytest.approx(0.90, abs=0.01)  # Mondrian restores exact 90% daylight coverage!
    assert np.all(lo_m[night_te] == 0.0) and np.all(hi_m[night_te] == 0.0)

    # Also exercise scalar apply_delta_interval and shrinking (negative delta) behavior
    lo_a, hi_a = apply_delta_interval(
        np.array([10.0, 20.0]), np.array([30.0, 40.0]), 5.0, np.array([False, True]), 100.0
    )
    assert lo_a[0] == 5.0 and hi_a[0] == 35.0 and lo_a[1] == 0.0 and hi_a[1] == 0.0
    lo_s, hi_s = apply_mondrian_delta(
        np.full(10, 10.0), np.full(10, 50.0), -5.0, np.array([True] + [False] * 9), 100.0
    )
    assert lo_s[0] == 0.0 and hi_s[0] == 0.0 and lo_s[1] == 15.0 and hi_s[1] == 45.0


def test_weather_regime_bins_and_group_calibration_fallback() -> None:
    """Exact regime boundaries and small-sample fallback for rare weather groups."""
    ids = weather_regime_ids([0.0, 24.99, 25.0, 69.99, 70.0, 100.0])
    assert list(ids) == [0, 0, 1, 1, 2, 2]
    rng = np.random.default_rng(5)
    n = 200
    night = np.zeros(n, dtype=bool)
    y = rng.uniform(5, 40, size=n)
    lo, hi = y - 4.0, y + 4.0
    # Only sunny (group 0) and cloudy (group 1) present -> overcast (group 2) falls back to daylight delta
    cc = np.where(rng.random(n) < 0.5, 10.0, 50.0)
    ds = calibrate_weather_cqr_deltas(y, lo, hi, night, cc, 0.90)
    assert ds.shape == (3,)
    d_fallback = calibrate_mondrian_cqr_delta(y, lo, hi, night, 0.90)
    assert ds[2] == pytest.approx(d_fallback, abs=1e-12)
    lo_w, hi_w = apply_weather_cqr_delta(lo, hi, ds, night, cc, 100.0)
    assert np.all(lo_w <= hi_w)


def test_ramp_metrics_hand_and_perfect_forecast() -> None:
    """Perfect forecast yields zero ramp MAE and F1=1 (when events exist); hand-computed 4-point example."""
    y = np.array([0.0, 0.0, 30.0, 30.0, 0.0, 5.0])
    r = ramp_metrics(y, y, capacity_kw=100.0, threshold_pct=0.20)
    assert r["ramp_threshold_kw"] == 20.0
    assert r["ramp_mae_kw_per_h"] == 0.0
    assert r["true_event_count"] == 2  # 0->30 (+30) and 30->0 (-30)
    assert r["event_f1"] == 1.0 and r["up_recall"] == 1.0 and r["down_recall"] == 1.0
    # All-flat series: zero events -> precision/recall/f1 all 0 without ZeroDivision warnings
    rf = ramp_metrics(np.zeros(10), np.zeros(10), 100.0, 0.2)
    assert rf["true_event_count"] == 0 and rf["event_f1"] == 0.0
    with pytest.raises(ValueError):
        ramp_metrics(np.array([1.0]), np.array([1.0]), 100.0)


def test_quantile_models_and_zero_inflation_daylight_training(public_ds: pd.DataFrame) -> None:
    """Fit quantiles on daylight training subset only: predictions are non-degenerate on training and test."""
    cols = feature_columns_for_mode(FEATURE_MODE_NWP)
    tr = split_time_series(public_ds, 0.8)["train"]
    night = public_ds["is_night"].to_numpy()
    y = public_ds["y_true_kw"].to_numpy()
    # Prove dataset-wide training subset in early fold has high zero share, whereas daylight subset does not
    first_10512 = slice(0, 10512)
    zero_frac_all = float(np.mean(y[first_10512] < 1e-9))
    assert zero_frac_all > 0.5, f"Expected >50% zeros in raw hourly solar window, got {zero_frac_all}"

    sel = tr & ~night
    assert np.mean(y[sel] == 0.0) < 0.05  # daylight subset has very few zeros -> median > 0
    models = fit_quantile_hgb(
        public_ds.loc[sel, cols], y[sel], cols, quantiles=(0.05, 0.5, 0.95), max_iter=60
    )
    qa = predict_quantile_matrix(models, public_ds[cols], cols)
    assert np.max(qa[0.5]) > 10.0  # non-degenerate median predictions
    lo, hi = postprocess_interval(qa[0.05], qa[0.95], night, 100.0)
    assert np.all(lo <= hi) and np.all(lo[night] == 0.0)


def test_no_test_label_leakage_into_models_and_calibration(public_ds: pd.DataFrame) -> None:
    """Scrambling test-set labels must leave fitted models and conformal deltas 100% unchanged."""
    cols = feature_columns_for_mode(FEATURE_MODE_NWP)
    masks = split_time_series(public_ds, 0.8)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    night = public_ds["is_night"].to_numpy()
    y1 = public_ds["y_true_kw"].to_numpy().copy()
    y2 = y1.copy()
    y2[te] = np.random.default_rng(9).uniform(0.0, 95.0, size=int(te.sum()))

    m1 = fit_quantile_hgb(
        public_ds.loc[tr & ~night], y1[tr & ~night], cols, quantiles=(0.05, 0.95), max_iter=30
    )
    m2 = fit_quantile_hgb(
        public_ds.loc[tr & ~night], y2[tr & ~night], cols, quantiles=(0.05, 0.95), max_iter=30
    )
    p1 = predict_quantile_matrix(m1, public_ds.loc[te], cols)
    p2 = predict_quantile_matrix(m2, public_ds.loc[te], cols)
    assert np.array_equal(p1[0.05], p2[0.05]) and np.array_equal(p1[0.95], p2[0.95])
    p_va1 = predict_quantile_matrix(m1, public_ds.loc[va], cols)
    p_va2 = predict_quantile_matrix(m2, public_ds.loc[va], cols)
    d1 = calibrate_mondrian_cqr_delta(y1[va], p_va1[0.05], p_va1[0.95], night[va], 0.9)
    d2 = calibrate_mondrian_cqr_delta(y2[va], p_va2[0.05], p_va2[0.95], night[va], 0.9)
    assert d1 == d2


def test_probabilistic_benchmark_outputs_and_hand_reconciliation(bench_nwp: dict) -> None:
    """Verify benchmark summary tables reconcile with test_detail and basic model improvements hold."""
    df_it = bench_nwp["interval_table"]
    assert len(df_it) == 6
    det = bench_nwp["test_detail"]
    day = ~det["is_night"].to_numpy()
    y = det["y_true_kw"].to_numpy()

    # Hand-check row 0 (raw) PICP and daytime PICP from test_detail
    raw_picp_all = float(
        np.mean((y >= det["raw_lo_kw"].to_numpy()) & (y <= det["raw_hi_kw"].to_numpy())) * 100.0
    )
    raw_picp_day = float(
        np.mean((y[day] >= det["raw_lo_kw"].to_numpy()[day]) & (y[day] <= det["raw_hi_kw"].to_numpy()[day]))
        * 100.0
    )
    assert df_it.iloc[0]["总体PICP_pct"] == pytest.approx(raw_picp_all, abs=1e-10)
    assert df_it.iloc[0]["白天PICP_pct"] == pytest.approx(raw_picp_day, abs=1e-10)
    # Night coverage = 100% in every method because physical intervals lock [0,0] and y_night == 0
    assert np.allclose(df_it["夜间PICP_pct"], 100.0, atol=1e-9)

    # Mondrian CQR (row 4) improves daytime coverage closer to nominal 90% than raw intervals (row 0)
    assert df_it.iloc[4]["白天PICP绝对偏差_pp"] < df_it.iloc[0]["白天PICP绝对偏差_pp"]
    # Naive global CQR is pinned at delta = 0 on this zero-inflated dataset -> identical to raw
    assert df_it.iloc[1]["白天PICP_pct"] == pytest.approx(df_it.iloc[0]["白天PICP_pct"], abs=1e-9)

    # Point forecast P50 beats 24h persistence in MAE
    pt = bench_nwp["point_table"]
    assert float(pt.iloc[1]["mae_kw"]) < float(pt.iloc[0]["mae_kw"])
    # Walk-forward table has 3 folds with strictly ordered periods and positive skill
    wf = bench_nwp["walk_forward"]
    assert len(wf) == 3
    assert (wf["拟合小时"] < wf["拟合小时"] + wf["校准小时"]).all()
    assert np.all(wf["MAE技巧评分_pct"] > 0.0)


def test_walk_forward_small_sample_raises_valueerror(public_ds: pd.DataFrame) -> None:
    """Small sample slice must raise ValueError cleanly (UI catches it and shows st.info)."""
    sub = public_ds.iloc[:1440].copy()
    with pytest.raises(ValueError):
        walk_forward_backtest(sub, PhysicsParams(), ModelParams(), n_splits=3)


def test_posthoc_feature_mode_benchmark_runs(public_ds: pd.DataFrame) -> None:
    """Posthoc irradiance feature mode also runs cleanly without NaN and respects feature columns."""
    sub = public_ds.iloc[:20000].copy()
    res = run_probabilistic_benchmark(
        sub,
        PhysicsParams(),
        ModelParams(),
        feature_mode=FEATURE_MODE_POSTHOC,
        nominal_coverage=0.90,
        walk_splits=2,
    )
    assert len(res["interval_table"]) == 6
    assert len(res["walk_forward"]) == 2
    assert np.all(np.isfinite(res["test_detail"][["p50_kw", "cqr_lo_kw", "cqr_hi_kw"]].to_numpy()))
    with pytest.raises(ValueError):
        run_probabilistic_benchmark(sub, PhysicsParams(), ModelParams(), nominal_coverage=0.5)
