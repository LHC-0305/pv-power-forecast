"""P2 分位数与爬坡深化深化单元测试：分位偏移精确覆盖、重排、CDF 插值对拍、PIT KS 手算与直接爬坡预警性质。"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from pv_forecast.config import FEATURE_MODE_NWP, ModelParams, PhysicsParams
from pv_forecast.data import load_nwp_forecast, load_public_weather, prepare_forecast_dataset
from pv_forecast.quantile_ramp_pit import (
    binary_event_prf1,
    calibrate_quantile_offsets,
    expected_abs_deviation_survival_integral,
    ks_uniformity_distance,
    postprocess_quantile_dict,
    quantile_cdf_values,
    quantile_ramp_probability,
    run_quantile_ramp_pit_benchmark,
    select_f1_optimal_threshold,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_calibrate_quantile_offsets_exact_order_statistic():
    """手算对拍：δτ 等于残差升序第 ceil(n·τ) 个次序统计量，且满足精确覆盖不等式。"""
    y = np.arange(1, 101, dtype=float) * 1.0  # 1..100，无重复值
    pred = {0.1: np.full(100, 10.0), 0.5: np.full(100, 50.0), 0.9: np.full(100, 90.0)}
    off = calibrate_quantile_offsets(y, pred)
    # 残差分别为 [-9..90]（-9 到 90 连续整数）等，tau=0.1 时 k=10
    for tau in (0.1, 0.5, 0.9):
        r = np.sort(y - pred[tau])
        k = int(math.ceil(100 * tau))
        assert off[tau] == pytest.approx(r[k - 1], abs=1e-12)
        adj = pred[tau] + off[tau]
        assert np.mean(y < adj) < tau <= np.mean(y <= adj)


def test_postprocess_quantile_dict_rearrangement_clipping_and_night_zero():
    """交叉分位重排后单调不减、截断到 [0, cap]，夜间全部锁死为 0。"""
    q = {
        0.1: np.array([-5.0, 80.0, 10.0]),
        0.5: np.array([50.0, 10.0, 30.0]),
        0.9: np.array([20.0, 40.0, 90.0]),
    }
    post, keys = postprocess_quantile_dict(q, is_night=[False, True, False], capacity_kw=70.0)
    assert keys == [0.1, 0.5, 0.9]
    for i in (0, 2):
        vals = [post[k][i] for k in keys]
        assert vals[0] <= vals[1] <= vals[2]
        assert all(0.0 <= v <= 70.0 for v in vals)
    assert (
        post[0.1][0] == 0.0 and post[0.5][0] == 20.0 and post[0.9][0] == 50.0
    )  # 排序前 [-5,50,20]→[0,20,50]
    assert all(post[k][1] == 0.0 for k in keys)
    assert post[0.9][2] == 70.0  # 原 90 截断到 cap=70


def test_quantile_cdf_values_uniform_exact_interior_and_monotone():
    """对 Uniform(a,b)，取 taus=[0.25,0.75] 对应精确分位点，插值 CDF 在 (a,b) 内严格等于 (x-a)/(b-a)。"""
    a, b = 10.0, 40.0
    taus = [0.25, 0.75]
    xs = np.linspace(5.0, 45.0, 81)  # 含支撑外点：x<10 应恰为 0，x>40 应恰为 1
    q_nodes = np.tile(np.array([a + 0.25 * (b - a), a + 0.75 * (b - a)]), (xs.size, 1))
    cdf = quantile_cdf_values(xs, q_nodes, taus, upper_bound=b, lower_bound=a)
    expected = np.clip((xs - a) / (b - a), 0.0, 1.0)
    np.testing.assert_allclose(cdf, expected, rtol=0.0, atol=1e-12)
    assert np.all(np.diff(cdf) >= 0.0)


def test_ks_uniformity_distance_exact_midpoint_grid():
    """闭式对拍：等距中点序列 u_i=(i+0.5)/n 的双侧 KS 距离精确等于 0.5/n；单点 0.5 对应 D=0.5。"""
    for n in (10, 100, 1000):
        u = [(i + 0.5) / n for i in range(n)]
        assert ks_uniformity_distance(u) == pytest.approx(0.5 / n, abs=1e-14)
    assert ks_uniformity_distance([0.5]) == pytest.approx(0.5, abs=1e-14)
    assert ks_uniformity_distance([0.0, 1.0]) == pytest.approx(0.5, abs=1e-14)


def test_expected_abs_deviation_integral_bounded_symmetric_uniform():
    """支撑 [-hi,hi] 上 E|X| 非负且不超上界；对 Uniform(-1,1) 稠密分位节点，积分逼近解析值 0.5。"""
    hi = 1.0
    taus = np.linspace(0.01, 0.99, 99).tolist()
    q_mat = np.tile(np.array(taus) * 2.0 - 1.0, (5, 1))  # Uniform(-1,1) 的精确分位函数
    eabs = expected_abs_deviation_survival_integral(
        q_mat, taus, lower_bound=-1.0, upper_bound=hi, n_grid=2001
    )
    assert np.all(eabs >= 0.0) and np.all(eabs <= hi)
    np.testing.assert_allclose(eabs, np.full(5, 0.5), rtol=0.0, atol=2e-3)


def test_quantile_ramp_probability_range_and_zero_first_hour():
    """爬坡概率落在 [0,1]、首小时置 0，确定性窄分布触发概率在 0 或 1 附近。"""
    taus = [0.05, 0.25, 0.5, 0.75, 0.95]
    # 样本 1：分布集中在 60（分位 [59,59.8,60,60.2,61]）；参考中位数 50 → 上升 10kW 超过阈值 8kW，概率应接近 1
    q_mat = np.array([[10, 15, 20, 25, 30], [59, 59.8, 60, 60.2, 61]], dtype=float)
    prob = quantile_ramp_probability(
        q_mat, median_series=[50.0, 50.0], taus=taus, capacity_kw=100.0, ramp_threshold_kw=8.0
    )
    assert prob[0] == 0.0
    assert np.all((prob >= 0.0) & (prob <= 1.0))
    # 精确手算：nodes_x=[0, 59, 59.8, 60, 60.2, 61, 100], nodes_y=[0,0.05,0.25,0.5,0.75,0.95,1]
    # 上行阈值 m+τ=58 落在 [0,59] 段：1−F(58) = 1 − (58/59)·0.05；下行阈值 m−τ=42 落在 [0,59] 段：F(42) = (42/59)·0.05
    expected_p1 = 1.0 - (58.0 / 59.0) * 0.05 + (42.0 / 59.0) * 0.05
    assert prob[1] == pytest.approx(expected_p1, abs=1e-12)


def test_binary_event_prf1_and_threshold_selection_handcheck():
    """P/R/F1/混淆计数手算对拍与 F1 阈值优选最优性检查。"""
    met = binary_event_prf1([True, True, False, False], [True, False, True, False])
    assert (met["tp"], met["fp"], met["fn"]) == (1, 1, 1)
    assert met["precision"] == pytest.approx(0.5)
    assert met["recall"] == pytest.approx(0.5)
    assert met["f1"] == pytest.approx(0.5)

    y = np.array([0, 0, 1, 1, 1], dtype=int)
    s = np.array([0.1, 0.2, 0.35, 0.6, 0.9])
    cands = [0.05, 0.15, 0.25, 0.5, 0.8]
    thr, best_f1 = select_f1_optimal_threshold(y, s, candidates=cands)
    best_enum = max(float(binary_event_prf1(y, s >= c)["f1"]) for c in cands)
    assert best_f1 == pytest.approx(best_enum, abs=1e-12)
    assert thr in cands
    # 并列时取较大阈值：thr=0.5 与 0.6 均完全分开 y=[1,0]，应返回 0.6
    thr_tie, f1_tie = select_f1_optimal_threshold([True, False], [1.0, 0.0], candidates=[0.5, 0.6])
    assert thr_tie == 0.6 and f1_tie == pytest.approx(1.0)


@pytest.fixture(scope="module")
def bench_small():
    """以较小迭代数跑通完整实时基准（约 15–25s），仅校验数学恒等式与跨模块内部对账（跨 OS 稳健）。"""
    nwp_df, _ = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    phys, params = PhysicsParams(), ModelParams()
    ds = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)
    return run_quantile_ramp_pit_benchmark(
        ds, phys, params, feature_mode=FEATURE_MODE_NWP, ramp_threshold_pct=0.20, train_ratio=0.8, max_iter=60
    )


def test_benchmark_live_internal_invariants_and_baseline_crosscheck(bench_small):
    """实时基准：6 行策略、P50 固定阈值与基线 ramp_metrics 差为 0、混淆矩阵守恒、覆盖均值对账。"""
    assert len(bench_small["ramp_table"]) == 6
    assert bench_small["crosscheck_p50_fixed_threshold_max_diff_vs_baseline"] == 0.0
    rel = bench_small["reliability_table"]
    cal = bench_small["calibration_summary"]
    assert float(rel["校准后覆盖绝对误差"].mean()) == pytest.approx(
        cal["mean_abs_quantile_coverage_err_calibrated"], abs=1e-14
    )
    for _, r in bench_small["ramp_table"].iterrows():
        assert int(r["TP"]) + int(r["FN"]) == int(r["真实事件数"])
        assert int(r["TP"]) + int(r["FP"]) == int(r["预警事件数"])
        assert 0.0 <= r["PR_AUC平均精度"] <= 1.0
    for arr in bench_small["test_flags"].values():
        assert set(np.unique(arr).tolist()).issubset({0, 1})


def test_quantile_ramp_export_offline_check_passes():
    """导出脚本 --check 纯标准库离线核验通过（只比对提交态 JSON/README/PNG，跨平台不依赖重训浮点尾差）。"""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "export_quantile_ramp_deepening.py"), "--check"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"--check 失败：\n{proc.stdout}\n{proc.stderr}"
    assert "OK" in proc.stdout
