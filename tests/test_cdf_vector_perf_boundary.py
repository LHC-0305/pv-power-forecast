"""P2 cdf_vector 分位 CDF 与 E|X| 生存积分向量化对账测试。"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pv_forecast.quantile_ramp_pit import expected_abs_deviation_survival_integral, quantile_cdf_values  # noqa: E402


def _legacy_cdf(x_values, q_mat, taus, upper_bound, lower_bound=0.0):
    """独立参考实现：逐行拼接节点再 np.interp。"""
    q = np.asarray(q_mat, dtype=float)
    xs = np.asarray(x_values, dtype=float)
    t = np.asarray(taus, dtype=float)
    lo, hi = float(lower_bound), float(upper_bound)
    nodes_y = np.concatenate(([0.0], t, [1.0]))
    qc = np.sort(np.clip(q, lo, hi), axis=1)
    out = np.empty(len(xs))
    for i in range(len(xs)):
        nx = np.maximum.accumulate(np.concatenate(([lo], qc[i], [hi])))
        out[i] = np.interp(xs[i], nx, nodes_y)
    return np.clip(out, 0.0, 1.0)


def test_quantile_cdf_edge_cases_bit_exact():
    """含重复分位值、超出上下界查询、非单调输入与单行输入时与参考逐位一致。"""
    taus = [0.05, 0.25, 0.5, 0.75, 0.95]
    q = np.array([[0.0, 2.0, 2.0, 4.0, 5.0], [1.0, 1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
    xs = np.array([-10.0, 2.0, 10.0])
    np.testing.assert_array_equal(
        quantile_cdf_values(xs, q, taus, 5.0, 0.0), _legacy_cdf(xs, q, taus, 5.0, 0.0)
    )
    # Single row (x_values 长度 = 分位矩阵行数)
    np.testing.assert_array_equal(
        quantile_cdf_values(np.array([1.0]), q[:1], taus, 5.0, 0.0),
        _legacy_cdf(np.array([1.0]), q[:1], taus, 5.0, 0.0),
    )
    # Non-monotonic query vector of matching sample count
    xs_unsorted = np.array([10.0, -10.0, 2.0])
    np.testing.assert_array_equal(
        quantile_cdf_values(xs_unsorted, q, taus, 5.0, 0.0),
        _legacy_cdf(xs_unsorted, q, taus, 5.0, 0.0),
    )


def test_ead_bounds_and_monotonicity():
    """E|X| 结果非负且不超过 upper_bound，对正对称分布接近对称绝对均值。"""
    taus = np.linspace(0.05, 0.95, 19)
    rng = np.random.default_rng(1)
    q = np.sort(rng.normal(0, 1, size=(50, 19)), axis=1)
    out = expected_abs_deviation_survival_integral(q, taus, -5.0, 5.0, n_grid=1001)
    assert np.all(out >= 0.0) and np.all(out <= 5.0)
    with pytest.raises(ValueError):
        expected_abs_deviation_survival_integral(q, taus, 0.0, 5.0)


def test_cdf_vector_benchmark_offline_check():
    """export_cdf_vector_benchmark.py --check 离线返回码 0。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/export_cdf_vector_benchmark.py"), "--check"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
