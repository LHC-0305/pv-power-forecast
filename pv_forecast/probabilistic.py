"""概率区间预测、分裂保形校准（CQR / Split Conformal）、滚动起点回测与光伏爬坡预警。

方法边界（严格防泄漏）：
- 分位数模型仅在训练集（train）拟合；
- 保形校准分位数仅在验证/校准集（val）计算非一致性分数得到，绝不接触测试集标签；
- 所有区间覆盖率（PICP）、区间宽度（MPIW）、Winkler 区间得分、Pinball 损失与爬坡事件
  指标均只在测试集（test）或滚动回测的留出测试块上评估。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from pv_forecast.config import (
    FEATURE_MODE_NWP,
    ModelParams,
    PhysicsParams,
    feature_columns_for_mode,
)
from pv_forecast.data import split_time_series
from pv_forecast.models import regression_metrics, skill_score_percent
from pv_forecast.physics import apply_physical_postprocess


def pinball_loss(y_true: np.ndarray, y_quantile: np.ndarray, quantile: float) -> float:
    """计算分位数回归的 Pinball 损失（越小越好，均值口径）。

    公式：L_tau = mean( max(tau*(y - q), (tau - 1)*(y - q)) )，其中 tau ∈ (0, 1)。
    当 tau = 0.5 时等价于 0.5 倍的平均绝对误差（MAE）。
    """
    tau = float(quantile)
    if not 0.0 < tau < 1.0:
        raise ValueError("quantile 必须位于 (0, 1) 开区间内。")
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(y_quantile, dtype=float)
    if y.shape != q.shape or y.size == 0:
        raise ValueError("y_true 与 y_quantile 必须形状相同且非空。")
    diff = y - q
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def postprocess_interval(
    lower: np.ndarray,
    upper: np.ndarray,
    is_night: np.ndarray,
    capacity_kw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """对预测区间做非交叉重排、装机上限/非负截断与夜间强制置零物理后处理。

    处理顺序：先非负与装机上限截断，再逐点排序保证 lower <= upper 恒成立，最后夜间同时置 0。
    """
    cap = float(capacity_kw)
    if cap <= 0.0:
        raise ValueError("capacity_kw 必须为正数。")
    lo = np.clip(np.asarray(lower, dtype=float), 0.0, cap)
    hi = np.clip(np.asarray(upper, dtype=float), 0.0, cap)
    if lo.shape != hi.shape or lo.shape != np.asarray(is_night).shape:
        raise ValueError("区间与夜间掩码形状必须一致。")
    out_lo = np.minimum(lo, hi)
    out_hi = np.maximum(lo, hi)
    night = np.asarray(is_night, dtype=bool)
    out_lo[night] = 0.0
    out_hi[night] = 0.0
    return out_lo, out_hi


def interval_metrics(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    nominal_coverage: float = 0.90,
    capacity_kw: float = 100.0,
) -> dict[str, float | int]:
    """计算区间预测的核心校准与锐度指标（PICP、MPIW、Winkler 区间得分及越界率）。

    Winkler 区间得分（对名义覆盖率 1-α）：
        S_α(l, u; y) = (u - l) + (2/α)(l - y)·1[y < l] + (2/α)(y - u)·1[y > u]
    该评分同时惩罚区间过宽（无信息）与过窄（欠覆盖越界），是严格一致（strictly consistent）评分规则。
    """
    nc = float(nominal_coverage)
    if not 0.0 < nc < 1.0:
        raise ValueError("nominal_coverage 必须位于 (0, 1) 开区间内。")
    alpha = 1.0 - nc
    t = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    mask = np.isfinite(t) & np.isfinite(lo) & np.isfinite(hi)
    n = int(mask.sum())
    if n == 0:
        raise ValueError("有效区间评估样本数为 0。")
    tv, lv, hv = t[mask], lo[mask], hi[mask]
    if np.any(hv < lv):
        raise ValueError("区间上界小于下界，请先调用 postprocess_interval。")
    width = hv - lv
    below = tv < lv
    above = tv > hv
    score = width + (2.0 / alpha) * (lv - tv) * below + (2.0 / alpha) * (tv - hv) * above
    return {
        "n_samples": n,
        "nominal_coverage_pct": nc * 100.0,
        "picp_pct": float(np.mean((tv >= lv) & (tv <= hv)) * 100.0),
        "mpiw_kw": float(np.mean(width)),
        "nmaw_pct": float(np.mean(width)) / float(capacity_kw) * 100.0,
        "interval_score_kw": float(np.mean(score)),
        "below_lo_pct": float(np.mean(below) * 100.0),
        "above_hi_pct": float(np.mean(above) * 100.0),
    }


def fit_quantile_hgb(
    X_train: pd.DataFrame,
    y_train: Sequence[float],
    feature_columns: Sequence[str],
    quantiles: Sequence[float] = (0.05, 0.50, 0.95),
    max_iter: int = 200,
    learning_rate: float = 0.06,
    max_leaf_nodes: int = 31,
    random_state: int = 42,
) -> dict[float, HistGradientBoostingRegressor]:
    """在训练集上拟合一组分位数 HistGradientBoosting 回归模型。

    使用 sklearn 内置 pinball 损失（loss='quantile'），固定迭代次数关闭早停以保证确定性，
    所有模型在线程数限制（2）下拟合，避免 CPU 过度订阅。
    """
    cols = list(feature_columns)
    qs = [float(q) for q in quantiles]
    if not qs or any(not 0.0 < q < 1.0 for q in qs):
        raise ValueError("quantiles 必须全部位于 (0, 1) 内。")
    X = pd.DataFrame(X_train)[cols]
    y = np.asarray(y_train, dtype=float)
    if len(y) != len(X) or y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("训练标签长度须与特征行数一致、非空且无 NaN/Inf。")
    if X.isna().any().any():
        raise ValueError("训练特征含缺失值 NaN。")
    models: dict[float, HistGradientBoostingRegressor] = {}
    with threadpool_limits(limits=2):
        for q in qs:
            m = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=int(max_iter),
                learning_rate=float(learning_rate),
                max_leaf_nodes=int(max_leaf_nodes),
                early_stopping=False,
                random_state=int(random_state),
            )
            m.fit(X, y)
            models[q] = m
    return models


def predict_quantile_matrix(
    models: Mapping[float, object],
    X: pd.DataFrame,
    feature_columns: Sequence[str],
) -> dict[float, np.ndarray]:
    """按给定特征列顺序对一组分位数模型批量预测（保持原始未截断输出）。"""
    cols = list(feature_columns)
    Xf = pd.DataFrame(X)[cols]
    out: dict[float, np.ndarray] = {}
    with threadpool_limits(limits=2):
        for q, m in models.items():
            out[float(q)] = np.asarray(m.predict(Xf), dtype=float)
    return out


def calibrate_cqr_delta(
    y_cal: Sequence[float],
    lower_cal: Sequence[float],
    upper_cal: Sequence[float],
    nominal_coverage: float = 0.90,
) -> float:
    """在校准集上计算 CQR（保形分位数回归）校正半宽 δ（带有限样本 ceil 修正）。

    非一致性分数 s_i = max(l_i - y_i, y_i - u_i)（允许为负，负值说明原区间过宽可收紧）。
    精确有限样本次序统计量秩 k = min(n_cal, max(1, ceil((n_cal + 1) * (1 - α))))（1 起始），
    直接取升序第 k 个次序统计量（不经过浮点插值），严格对应 Lei et al. (2018) 保形覆盖保证。
    """
    y = np.asarray(y_cal, dtype=float)
    lo = np.asarray(lower_cal, dtype=float)
    hi = np.asarray(upper_cal, dtype=float)
    n = int(y.size)
    if n == 0 or lo.shape != y.shape or hi.shape != y.shape:
        raise ValueError("校准集数组必须非空且形状一致。")
    alpha = 1.0 - float(nominal_coverage)
    scores = np.sort(np.maximum(lo - y, y - hi))
    k = min(n, max(1, int(np.ceil((n + 1.0) * (1.0 - alpha) - 1e-12))))
    return float(scores[k - 1])


def calibrate_symmetric_delta(
    y_cal: Sequence[float],
    median_cal: Sequence[float],
    nominal_coverage: float = 0.90,
) -> float:
    """在校准集上计算以点预测中位数为中心的对称 Split Conformal 半宽 δ（非负）。"""
    y = np.asarray(y_cal, dtype=float)
    m = np.asarray(median_cal, dtype=float)
    n = int(y.size)
    if n == 0 or m.shape != y.shape:
        raise ValueError("校准集标签与中位数预测必须非空且形状一致。")
    alpha = 1.0 - float(nominal_coverage)
    scores = np.sort(np.abs(y - m))
    k = min(n, max(1, int(np.ceil((n + 1.0) * (1.0 - alpha) - 1e-12))))
    return max(0.0, float(scores[k - 1]))


def apply_delta_interval(
    lower: np.ndarray,
    upper: np.ndarray,
    delta: float,
    is_night: np.ndarray,
    capacity_kw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """对原始区间两侧同时外扩 δ（delta 可负表示收紧）并施加物理区间后处理。"""
    lo = np.asarray(lower, dtype=float) - float(delta)
    hi = np.asarray(upper, dtype=float) + float(delta)
    return postprocess_interval(lo, hi, is_night, capacity_kw)


def ramp_metrics(
    y_true: Sequence[float],
    y_pred: Sequence[float],
    capacity_kw: float,
    threshold_pct: float = 0.20,
) -> dict[str, float | int]:
    """计算逐小时功率爬坡（Ramp）幅值误差与上行/下行爬坡事件预警命中率。

    定义（Δt = 1h）：ΔP_t = P_t - P_{t-1}，爬坡事件阈值 τ = threshold_pct × 额定交流容量。
    上行事件：ΔP_t >= +τ；下行事件：ΔP_t <= -τ；任一方向事件：|ΔP_t| >= τ。
    同时输出爬坡幅值 MAE（kW/h）与合并方向爬坡事件 Precision / Recall / F1。
    """
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if t.shape != p.shape or t.size < 2:
        raise ValueError("爬坡评估需要长度 >= 2 且形状一致的序列。")
    if float(capacity_kw) <= 0.0 or not 0.0 < float(threshold_pct) < 2.0:
        raise ValueError("capacity_kw 必须为正，threshold_pct 须在 (0, 2) 内。")
    thr = float(threshold_pct) * float(capacity_kw)
    dt = np.diff(t)
    dp = np.diff(p)
    both = np.isfinite(dt) & np.isfinite(dp)
    dt, dp = dt[both], dp[both]
    n = int(dt.size)
    if n == 0:
        raise ValueError("相邻有效小时对为空。")

    up_t, up_p = dt >= thr, dp >= thr
    dn_t, dn_p = dt <= -thr, dp <= -thr
    ev_t = up_t | dn_t
    ev_p = up_p | dn_p

    def _prf1(pred_b: np.ndarray, true_b: np.ndarray) -> tuple[float, float, float, int, int, int]:
        tp = int(np.sum(pred_b & true_b))
        fp = int(np.sum(pred_b & ~true_b))
        fn = int(np.sum(~pred_b & true_b))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        return prec, rec, f1, tp, fp, fn

    up_pr = _prf1(up_p, up_t)
    dn_pr = _prf1(dn_p, dn_t)
    ev_pr = _prf1(ev_p, ev_t)
    return {
        "ramp_threshold_kw": float(thr),
        "n_pairs": n,
        "ramp_mae_kw_per_h": float(np.mean(np.abs(dt - dp))),
        "true_event_count": int(np.sum(ev_t)),
        "pred_event_count": int(np.sum(ev_p)),
        "event_precision": ev_pr[0],
        "event_recall": ev_pr[1],
        "event_f1": ev_pr[2],
        "event_tp": ev_pr[3],
        "event_fp": ev_pr[4],
        "event_fn": ev_pr[5],
        "up_recall": up_pr[1],
        "up_f1": up_pr[2],
        "down_recall": dn_pr[1],
        "down_f1": dn_pr[2],
    }


def calibrate_mondrian_cqr_delta(
    y_cal: Sequence[float],
    lower_cal: Sequence[float],
    upper_cal: Sequence[float],
    is_night_cal: Sequence[bool],
    nominal_coverage: float = 0.90,
) -> float:
    """昼/夜分组（Mondrian）保形 CQR 校准：只在白天校准集上计算非一致性分数分位数。

    夜间物理区间 [0, 0] 已包含 y=0，边际覆盖率为 100%；若把夜间 s_i=0 大量点质量混入分位数，
    会使经验 CDF 在 0 处发生大跳跃（尤其当原始区间已过度覆盖时），令 δ 被 0 点质量“钉住”而失效。
    只在白天子集计算分位数即可保证白天条件覆盖概率 P(y ∈ [l-δ, u+δ] | day) >= 1 - α（交换性下）。
    """
    y = np.asarray(y_cal, dtype=float)
    lo = np.asarray(lower_cal, dtype=float)
    hi = np.asarray(upper_cal, dtype=float)
    day = ~np.asarray(is_night_cal, dtype=bool)
    yd = y[day]
    if yd.size < 20:
        raise ValueError("白天校准样本数必须 >= 20，否则分位数估计不稳定。")
    return calibrate_cqr_delta(y[day], lo[day], hi[day], nominal_coverage)


def calibrate_daytime_symmetric_delta(
    y_cal: Sequence[float],
    median_cal: Sequence[float],
    is_night_cal: Sequence[bool],
    nominal_coverage: float = 0.90,
) -> float:
    """昼/夜分组对称保形：仅在白天校准集上计算 |y - median| 的修正分位数 δ。"""
    y = np.asarray(y_cal, dtype=float)
    m = np.asarray(median_cal, dtype=float)
    day = ~np.asarray(is_night_cal, dtype=bool)
    if int(day.sum()) < 20:
        raise ValueError("白天校准样本数必须 >= 20。")
    return calibrate_symmetric_delta(y[day], m[day], nominal_coverage)


def apply_mondrian_delta(
    lower: np.ndarray,
    upper: np.ndarray,
    delta: float | np.ndarray,
    is_night: np.ndarray,
    capacity_kw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """对白天区间外扩 δ（标量或逐样本数组，可负表示收紧），夜间严格保持物理区间 [0, 0]。"""
    d = np.asarray(delta, dtype=float)
    lo = np.asarray(lower, dtype=float) - d
    hi = np.asarray(upper, dtype=float) + d
    out_lo, out_hi = postprocess_interval(lo, hi, is_night, capacity_kw)
    night = np.asarray(is_night, dtype=bool)
    out_lo[night] = 0.0
    out_hi[night] = 0.0
    return out_lo, out_hi


WEATHER_CLOUD_BINS = ((-1.0, 25.0, "晴天"), (25.0, 70.0, "多云"), (70.0, 101.0, "阴天"))


def weather_regime_ids(fc_cloudcover: Sequence[float]) -> np.ndarray:
    """按预报云量（NWP 预报量，预测时刻已知、无未来泄漏）返回 0/1/2 三档天气组别编号。

    编号约定：0=晴天（<25%），1=多云（25%–70%），2=阴天（>70%）。
    """
    cc = np.asarray(fc_cloudcover, dtype=float)
    out = np.zeros(cc.shape, dtype=int)
    out[(cc >= 25.0) & (cc < 70.0)] = 1
    out[cc >= 70.0] = 2
    return out


def calibrate_weather_cqr_deltas(
    y_cal: Sequence[float],
    lower_cal: Sequence[float],
    upper_cal: Sequence[float],
    is_night_cal: Sequence[bool],
    fc_cloud_cal: Sequence[float],
    nominal_coverage: float = 0.90,
) -> np.ndarray:
    """昼内再按预报云量三档分组的条件 CQR 校准：返回长度为 3 的各组保形修正量 δ_g（kW）。

    若校准样本在各组内满足条件交换性，则由保形分位数定义，测试时各组条件覆盖率
    P(y ∈ [l-δ_g, u+δ_g] | group=g, day) >= 1 - α 在期望意义下成立（相比仅全局昼间校准进一步缓解组间偏差）。
    当某组白天校准样本少于 20 小时，自动回退到白天合并 δ，保证小样本稳健。
    """
    y = np.asarray(y_cal, dtype=float)
    lo = np.asarray(lower_cal, dtype=float)
    hi = np.asarray(upper_cal, dtype=float)
    day = ~np.asarray(is_night_cal, dtype=bool)
    grp = weather_regime_ids(fc_cloud_cal)
    deltas = np.zeros(3, dtype=float)
    for g in range(3):
        sel = day & (grp == g)
        if int(sel.sum()) < 20:
            deltas[g] = calibrate_mondrian_cqr_delta(
                y_cal, lower_cal, upper_cal, is_night_cal, nominal_coverage
            )
        else:
            deltas[g] = calibrate_cqr_delta(y[sel], lo[sel], hi[sel], nominal_coverage)
    return deltas


def apply_weather_cqr_delta(
    lower: np.ndarray,
    upper: np.ndarray,
    deltas: Sequence[float],
    is_night: np.ndarray,
    fc_cloudcover: Sequence[float],
    capacity_kw: float,
) -> tuple[np.ndarray, np.ndarray]:
    """按每个样本所属的天气组别施加对应的 δ_g，夜间严格锁定 [0, 0]。"""
    grp = weather_regime_ids(fc_cloudcover)
    d_vec = np.asarray(deltas, dtype=float)[grp]
    return apply_mondrian_delta(lower, upper, d_vec, is_night, capacity_kw)


def walk_forward_backtest(
    dataset: pd.DataFrame,
    phys: PhysicsParams,
    params: ModelParams,
    feature_mode: str = FEATURE_MODE_NWP,
    n_splits: int = 3,
    nominal_coverage: float = 0.90,
) -> pd.DataFrame:
    """扩展窗（Expanding Window）滚动起点回测：评估跨季节点预测与昼/夜分组保形覆盖率稳定性。

    时间轴均分为 n_splits + 1 个连续块；第 k 折以前 k 块为可用历史，取其中最近 20% 为保形校准集、
    更早部分为模型拟合集，紧接着的第 k+1 块为测试集。严格保证 拟合 < 校准 < 测试 时间顺序，无泄漏。
    分位数模型仅在该折白天训练样本上拟合，保形 δ 仅在该折白天校准样本上计算。
    """
    feature_cols = feature_columns_for_mode(feature_mode)
    valid = dataset.reset_index(drop=True)
    n = len(valid)
    if n_splits < 2:
        raise ValueError("n_splits 必须 >= 2。")
    block = n // (n_splits + 1)
    if block < 720:
        raise ValueError("样本总量不足以支撑每折 >= 720h 的滚动测试块。")

    y = valid["y_true_kw"].to_numpy(dtype=float)
    night = valid["is_night"].to_numpy(dtype=bool)
    ts = pd.DatetimeIndex(valid["timestamp"])
    cap = phys.ac_capacity_kw
    nc = float(nominal_coverage)
    q_lo, q_mid, q_hi = round((1.0 - nc) / 2.0, 4), 0.50, round(1.0 - (1.0 - nc) / 2.0, 4)
    rows: list[dict[str, object]] = []
    for k in range(1, n_splits + 1):
        end_hist = k * block
        test_end = min(n, (k + 1) * block)
        n_cal = max(336, int(round(end_hist * 0.20)))
        fit_end = end_hist - n_cal
        if fit_end < 720:
            raise ValueError("拟合段长度不足 720h。")

        fit_mask = np.zeros(n, dtype=bool)
        fit_mask[:fit_end] = True
        cal_mask = np.zeros(n, dtype=bool)
        cal_mask[fit_end:end_hist] = True
        te = np.zeros(n, dtype=bool)
        te[end_hist:test_end] = True

        X = valid[feature_cols]
        models = fit_quantile_hgb(
            X.loc[fit_mask & ~night],
            y[fit_mask & ~night],
            feature_cols,
            quantiles=(q_lo, q_mid, q_hi),
            max_iter=160,
            learning_rate=params.hgb_learning_rate,
            max_leaf_nodes=params.hgb_max_leaf_nodes,
            random_state=params.random_seed,
        )
        qa = predict_quantile_matrix(models, X, feature_cols)
        med_all = apply_physical_postprocess(qa[q_mid], night, cap)
        lo_raw, hi_raw = postprocess_interval(qa[q_lo], qa[q_hi], night, cap)
        d_cqr = calibrate_mondrian_cqr_delta(
            y[cal_mask], lo_raw[cal_mask], hi_raw[cal_mask], night[cal_mask], nc
        )
        d_sym = calibrate_daytime_symmetric_delta(y[cal_mask], med_all[cal_mask], night[cal_mask], nc)
        lo_cqr, hi_cqr = apply_mondrian_delta(lo_raw, hi_raw, d_cqr, night, cap)
        lo_sym, hi_sym = apply_mondrian_delta(med_all, med_all, d_sym, night, cap)
        fc_cal_all = valid["fc_cloudcover"].to_numpy(dtype=float)
        d_wc = calibrate_weather_cqr_deltas(
            y[cal_mask], lo_raw[cal_mask], hi_raw[cal_mask], night[cal_mask], fc_cal_all[cal_mask], nc
        )
        lo_wc, hi_wc = apply_weather_cqr_delta(lo_raw, hi_raw, d_wc, night, fc_cal_all, cap)

        t_te, m_te_p = y[te], med_all[te]
        pers = np.nan_to_num(valid["power_lag_24"].to_numpy(dtype=float), nan=0.0)
        m_te = regression_metrics(t_te, m_te_p, cap)
        m_pers = regression_metrics(t_te, pers[te], cap)
        day_te = ~night[te]
        ic_raw = interval_metrics(t_te, lo_raw[te], hi_raw[te], nc, cap)
        ic_cqr = interval_metrics(t_te, lo_cqr[te], hi_cqr[te], nc, cap)
        ic_sym = interval_metrics(t_te, lo_sym[te], hi_sym[te], nc, cap)
        day_picp_raw = float(
            np.mean((t_te[day_te] >= lo_raw[te][day_te]) & (t_te[day_te] <= hi_raw[te][day_te])) * 100.0
        )
        day_picp_cqr = float(
            np.mean((t_te[day_te] >= lo_cqr[te][day_te]) & (t_te[day_te] <= hi_cqr[te][day_te])) * 100.0
        )
        day_picp_sym = float(
            np.mean((t_te[day_te] >= lo_sym[te][day_te]) & (t_te[day_te] <= hi_sym[te][day_te])) * 100.0
        )
        day_picp_wc = float(
            np.mean((t_te[day_te] >= lo_wc[te][day_te]) & (t_te[day_te] <= hi_wc[te][day_te])) * 100.0
        )
        ic_wc = interval_metrics(t_te, lo_wc[te], hi_wc[te], nc, cap)

        rows.append(
            {
                "折次": k,
                "拟合区间": f"{str(ts[0])[:10]} ~ {str(ts[fit_end - 1])[:10]}",
                "校准区间": f"{str(ts[fit_end])[:10]} ~ {str(ts[end_hist - 1])[:10]}",
                "测试区间": f"{str(ts[end_hist])[:10]} ~ {str(ts[test_end - 1])[:10]}",
                "拟合小时": int(fit_end),
                "校准小时": int(n_cal),
                "测试小时": int(test_end - end_hist),
                "P50_MAE_kW": m_te["mae_kw"],
                "P50_RMSE_kW": m_te["rmse_kw"],
                "MAE技巧评分_pct": skill_score_percent(m_te["mae_kw"], m_pers["mae_kw"]),
                "原始白天PICP_pct": day_picp_raw,
                "CQR白天PICP_pct": day_picp_cqr,
                "对称保形白天PICP_pct": day_picp_sym,
                "天气分组CQR白天PICP_pct": day_picp_wc,
                "天气分组CQR_Winkler_kW": ic_wc["interval_score_kw"],
                "原始Winkler_kW": ic_raw["interval_score_kw"],
                "昼间CQR_Winkler_kW": ic_cqr["interval_score_kw"],
                "对称保形Winkler_kW": ic_sym["interval_score_kw"],
                "CQR总体PICP_pct": ic_cqr["picp_pct"],
                "CQR白天宽度_kW": float(np.mean((hi_cqr[te] - lo_cqr[te])[day_te])),
            }
        )
    return pd.DataFrame(rows)


def run_probabilistic_benchmark(
    dataset: pd.DataFrame,
    phys: PhysicsParams,
    params: ModelParams,
    feature_mode: str = FEATURE_MODE_NWP,
    nominal_coverage: float = 0.90,
    ramp_threshold_pct: float = 0.20,
    walk_splits: int = 3,
    train_ratio: float = 0.8,
) -> dict[str, object]:
    """概率预测、昼夜分组保形校准、分天气覆盖率、爬坡预警与滚动回测一站式基准。

    单一函数供 Streamlit 页签、examples、单元测试与 README 导出脚本共同调用，保证口径与数字 100% 同源。
    返回 interval_table（总体与白天覆盖率并列）、by_weather_coverage、point_table、ramp_table、
    walk_forward、calibration_deltas 及 test_detail（逐小时明细供画图与手算复核）。
    """
    nc = float(nominal_coverage)
    if not 0.70 <= nc <= 0.98:
        raise ValueError("nominal_coverage 建议在 [0.70, 0.98] 区间内。")
    alpha = 1.0 - nc
    q_lo, q_mid, q_hi = round(alpha / 2.0, 4), 0.50, round(1.0 - alpha / 2.0, 4)
    cols = feature_columns_for_mode(feature_mode)
    masks = split_time_series(dataset, train_ratio=train_ratio)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    if int(va.sum()) < 200 or int(te.sum()) < 200:
        raise ValueError("验证集或测试集样本过少（需 >=200h），无法可靠做保形校准与覆盖检验。")

    X = dataset[cols]
    y = dataset["y_true_kw"].to_numpy(dtype=float)
    night = dataset["is_night"].to_numpy(dtype=bool)
    cap = phys.ac_capacity_kw

    models = fit_quantile_hgb(
        X.loc[tr & ~night],
        y[tr & ~night],
        cols,
        quantiles=(q_lo, q_mid, q_hi),
        max_iter=200,
        learning_rate=params.hgb_learning_rate,
        max_leaf_nodes=params.hgb_max_leaf_nodes,
        random_state=params.random_seed,
    )
    qa = predict_quantile_matrix(models, X, cols)
    lo_raw, hi_raw = postprocess_interval(qa[q_lo], qa[q_hi], night, cap)
    med_post = apply_physical_postprocess(qa[q_mid], night, cap)

    # 1) 朴素全局保形（把夜间 s=0 混入总体，演示其失真）
    d_cqr_naive = calibrate_cqr_delta(y[va], lo_raw[va], hi_raw[va], nc)
    d_sym_naive = calibrate_symmetric_delta(y[va], med_post[va], nc)
    lo_ncqr, hi_ncqr = apply_mondrian_delta(lo_raw, hi_raw, d_cqr_naive, night, cap)
    lo_nsym, hi_nsym = apply_mondrian_delta(med_post, med_post, d_sym_naive, night, cap)
    # 2) 昼/夜分组（Mondrian）保形：白天子集上校准，夜间锁 [0,0]
    d_cqr = calibrate_mondrian_cqr_delta(y[va], lo_raw[va], hi_raw[va], night[va], nc)
    d_sym = calibrate_daytime_symmetric_delta(y[va], med_post[va], night[va], nc)
    lo_cqr, hi_cqr = apply_mondrian_delta(lo_raw, hi_raw, d_cqr, night, cap)
    lo_sym, hi_sym = apply_mondrian_delta(med_post, med_post, d_sym, night, cap)
    # 3) 昼内天气分组（条件）CQR：按 NWP 预报云量分组独立校准 δ_g
    fc_cc = dataset["fc_cloudcover"].to_numpy(dtype=float)
    deltas_w = calibrate_weather_cqr_deltas(y[va], lo_raw[va], hi_raw[va], night[va], fc_cc[va], nc)
    lo_wc, hi_wc = apply_weather_cqr_delta(lo_raw, hi_raw, deltas_w, night, fc_cc, cap)

    yt = y[te]
    methods = (
        ("未校准原始分位数区间", lo_raw[te], hi_raw[te]),
        ("朴素全局 CQR（混入夜间零点）", lo_ncqr[te], hi_ncqr[te]),
        ("朴素全局对称 Split Conformal（混入夜间零点）", lo_nsym[te], hi_nsym[te]),
        ("昼/夜分组对称 Split Conformal", lo_sym[te], hi_sym[te]),
        ("昼/夜分组 CQR（白天边际校准，推荐默认）", lo_cqr[te], hi_cqr[te]),
        ("昼内天气分组 CQR（条件校准消融）", lo_wc[te], hi_wc[te]),
    )
    interval_rows: list[dict[str, object]] = []
    night_te = night[te]
    day_te = ~night_te
    for name, lo_v, hi_v in methods:
        im = interval_metrics(yt, lo_v, hi_v, nc, cap)
        picp_day = float(np.mean((yt[day_te] >= lo_v[day_te]) & (yt[day_te] <= hi_v[day_te])) * 100.0)
        picp_night = float(
            np.mean((yt[night_te] >= lo_v[night_te]) & (yt[night_te] <= hi_v[night_te])) * 100.0
        )
        width_day = float(np.mean((hi_v - lo_v)[day_te]))
        interval_rows.append(
            {
                "区间方法": name,
                "总体PICP_pct": im["picp_pct"],
                "总体PICP偏差_pp": im["picp_pct"] - nc * 100.0,
                "白天PICP_pct": picp_day,
                "白天PICP绝对偏差_pp": abs(picp_day - nc * 100.0),
                "白天PICP偏差_pp": picp_day - nc * 100.0,
                "夜间PICP_pct": picp_night,
                "总体平均宽度_kW": im["mpiw_kw"],
                "白天平均宽度_kW": width_day,
                "Winkler区间得分_kW": im["interval_score_kw"],
                "全时段漏出下界_pct": im["below_lo_pct"],
                "全时段漏出上界_pct": im["above_hi_pct"],
            }
        )
    interval_table = pd.DataFrame(interval_rows)

    # 分天气类型覆盖率（仅统计白天样本，对比 原始 / 昼间边际CQR / 昼内天气分组CQR）
    yt_d = yt[day_te]
    lr_d, hr_d = lo_raw[te][day_te], hi_raw[te][day_te]
    lc_d, hc_d = lo_cqr[te][day_te], hi_cqr[te][day_te]
    lw_d, hw_d = lo_wc[te][day_te], hi_wc[te][day_te]
    cc_d = fc_cc[te][day_te]
    cc_bins = [
        (-1.0, 25.0, "晴天（预报云量<25%）"),
        (25.0, 70.0, "多云（25%–70%）"),
        (70.0, 101.0, "阴天（云量>70%）"),
    ]
    w_rows: list[dict[str, object]] = []
    for lo_b, hi_b, label in cc_bins:
        sel = (cc_d >= lo_b) & (cc_d < hi_b)
        if int(sel.sum()) == 0:
            continue
        im_r = interval_metrics(yt_d[sel], lr_d[sel], hr_d[sel], nc, cap)
        im_c = interval_metrics(yt_d[sel], lc_d[sel], hc_d[sel], nc, cap)
        im_w = interval_metrics(yt_d[sel], lw_d[sel], hw_d[sel], nc, cap)
        w_rows.append(
            {
                "白天天气分组": label,
                "样本小时": int(sel.sum()),
                "原始PICP_pct": im_r["picp_pct"],
                "昼间CQR_PICP_pct": im_c["picp_pct"],
                "天气分组CQR_PICP_pct": im_w["picp_pct"],
                "原始宽度_kW": im_r["mpiw_kw"],
                "昼间CQR宽度_kW": im_c["mpiw_kw"],
                "天气分组CQR宽度_kW": im_w["mpiw_kw"],
            }
        )
    by_weather = pd.DataFrame(w_rows)
    dev_raw = [abs(r["原始PICP_pct"] - nc * 100.0) for _, r in by_weather.iterrows()]
    dev_cqr = [abs(r["昼间CQR_PICP_pct"] - nc * 100.0) for _, r in by_weather.iterrows()]
    dev_wc = [abs(r["天气分组CQR_PICP_pct"] - nc * 100.0) for _, r in by_weather.iterrows()]

    # 点预测对比：P50 分位中位数 vs 24h 持续法
    pers_t = np.nan_to_num(dataset["power_lag_24"].to_numpy(dtype=float)[te], nan=0.0)
    m_p50 = regression_metrics(yt, med_post[te], cap)
    m_pers = regression_metrics(yt, pers_t, cap)
    point_table = pd.DataFrame(
        [
            {
                "模型": "24h 持续法基准",
                **{k: m_pers[k] for k in ("mae_kw", "rmse_kw", "r2", "nrmse_pct", "bias_kw")},
            },
            {
                "模型": "白天分位数 HGB-P50",
                **{k: m_p50[k] for k in ("mae_kw", "rmse_kw", "r2", "nrmse_pct", "bias_kw")},
            },
        ]
    )

    ramp_rows = []
    for name, pred in (("24h 持续法基准", pers_t), ("白天分位数 HGB-P50", med_post[te])):
        rm = ramp_metrics(yt, pred, cap, ramp_threshold_pct)
        ramp_rows.append(
            {
                "模型": name,
                "爬坡阈值_kW": rm["ramp_threshold_kw"],
                "爬坡幅值MAE_kW每h": rm["ramp_mae_kw_per_h"],
                "真实爬坡事件数": rm["true_event_count"],
                "预警事件数": rm["pred_event_count"],
                "事件Precision": rm["event_precision"],
                "事件Recall": rm["event_recall"],
                "事件F1": rm["event_f1"],
                "上行Recall": rm["up_recall"],
                "下行Recall": rm["down_recall"],
            }
        )
    ramp_table = pd.DataFrame(ramp_rows)

    wf_table = walk_forward_backtest(
        dataset, phys, params, feature_mode, n_splits=walk_splits, nominal_coverage=nc
    )
    ts_test = dataset.loc[te, "timestamp"].to_numpy()
    detail_test = pd.DataFrame(
        {
            "timestamp": ts_test,
            "is_night": night_te,
            "y_true_kw": yt,
            "p50_kw": med_post[te],
            "raw_lo_kw": lo_raw[te],
            "raw_hi_kw": hi_raw[te],
            "cqr_lo_kw": lo_cqr[te],
            "cqr_hi_kw": hi_cqr[te],
            "sym_lo_kw": lo_sym[te],
            "sym_hi_kw": hi_sym[te],
            "wcqr_lo_kw": lo_wc[te],
            "wcqr_hi_kw": hi_wc[te],
            "fc_cloudcover": fc_cc[te],
        }
    )
    return {
        "nominal_coverage": nc,
        "quantiles": (q_lo, q_mid, q_hi),
        "delta_cqr_naive_kw": d_cqr_naive,
        "delta_sym_naive_kw": d_sym_naive,
        "delta_cqr_kw": d_cqr,
        "delta_sym_kw": d_sym,
        "delta_weather_cqr_kw": [float(x) for x in deltas_w],
        "weather_group_abs_dev_mean_raw_pp": float(np.mean(dev_raw)),
        "weather_group_abs_dev_mean_daylight_cqr_pp": float(np.mean(dev_cqr)),
        "weather_group_abs_dev_mean_weather_cqr_pp": float(np.mean(dev_wc)),
        "weather_group_max_abs_dev_raw_pp": float(np.max(dev_raw)),
        "weather_group_max_abs_dev_daylight_cqr_pp": float(np.max(dev_cqr)),
        "weather_group_max_abs_dev_weather_cqr_pp": float(np.max(dev_wc)),
        "daytime_share_test_pct": float(np.mean(day_te) * 100.0),
        "interval_table": interval_table,
        "by_weather_coverage": by_weather,
        "point_table": point_table,
        "ramp_table": ramp_table,
        "walk_forward": wf_table,
        "walk_forward_summary": {
            "mae_mean_kw": float(wf_table["P50_MAE_kW"].mean()),
            "mae_std_kw": float(wf_table["P50_MAE_kW"].std(ddof=1)) if len(wf_table) > 1 else 0.0,
            "skill_mean_pct": float(wf_table["MAE技巧评分_pct"].mean()),
            "skill_min_pct": float(wf_table["MAE技巧评分_pct"].min()),
            "day_picp_mean_pct": float(wf_table["CQR白天PICP_pct"].mean()),
            "day_picp_min_pct": float(wf_table["CQR白天PICP_pct"].min()),
            "day_picp_max_pct": float(wf_table["CQR白天PICP_pct"].max()),
            "wc_day_picp_mean_pct": float(wf_table["天气分组CQR白天PICP_pct"].mean()),
            "wc_day_picp_min_pct": float(wf_table["天气分组CQR白天PICP_pct"].min()),
            "wc_day_picp_max_pct": float(wf_table["天气分组CQR白天PICP_pct"].max()),
            "wc_winkler_mean_kw": float(wf_table["天气分组CQR_Winkler_kW"].mean()),
            "raw_winkler_mean_kw": float(wf_table["原始Winkler_kW"].mean()),
            "cqr_winkler_mean_kw": float(wf_table["昼间CQR_Winkler_kW"].mean()),
        },
        "test_detail": detail_test,
    }
