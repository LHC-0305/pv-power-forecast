"""多分位概率校准（分位保形偏移 + PIT 可靠性/KS）与直接爬坡分布建模跃迁概率预警。

核心与界面完全解耦（纯 numpy / pandas / sklearn / threadpoolctl，不 import streamlit）。
严格防泄漏边界：
- 水平分位 HGB 与直接爬坡分位 HGB 都只在训练集（train）拟合，水平模型只用白天训练样本，夜间物理锁定 [0]；
- 分位残差校准偏移 δ_tau（残差经验分位的精确次序统计量）只在白天校准集（val & ~night）计算；
- 爬坡预警阈值与融合权重 α 全部只在验证集（val）上优选（F1 并列取较大阈值；α 最大化验证集 PR-AUC），
  测试集（test）只做一次最终评估；所有特征均为 NWP 预报量、天文几何量或日前预测的 P50 轨迹，
  不包含任何未来实测功率或 t 时刻实测功率。

与上一轮基准（probabilistic.py）的严格对账：
- 本模块单线程拟合 Q50 得到的未重排中位数 ``p50_raw`` 与上一轮 ``run_probabilistic_benchmark``
  的 ``med_post`` 完全一致，因此固定物理阈值下的 P50 爬坡 Precision/Recall/F1 与上一轮 ``ramp_table``
  严格相等（运行末尾自动断言最大差 < 1e-12）。
- 独立训练的多个分位模型存在分位交叉（crossing），区间/CDF 评估前做非交叉重排（rearrangement），
  但重排会改变部分样本的中位数次序值，因此点预测与 P50 差分基线始终使用未重排的真实 Q50 输出。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from pv_forecast.config import (
    FEATURE_MODE_NWP,
    ModelParams,
    PhysicsParams,
    feature_columns_for_mode,
)
from pv_forecast.data import split_time_series
from pv_forecast.physics import apply_physical_postprocess
from pv_forecast.probabilistic import pinball_loss, ramp_metrics


def calibrate_quantile_offsets(
    y_cal_day: Sequence[float],
    quantile_preds_cal_day: Mapping[float, Sequence[float]],
) -> dict[float, float]:
    """在白天校准集上为每个分位 tau 计算保形分位偏移 δ_tau（残差经验分位精确次序统计量）。

    残差 r_i = y_i − q_tau(x_i) 升序排列后取第 k = min(n, max(1, ceil(n·tau))) 个次序统计量
    s_(k)（1 起始索引，不做线性插值）。对任意样本集合严格满足精确覆盖不等式：
        mean(y_cal < q_tau + δ_tau) < tau <= mean(y_cal <= q_tau + δ_tau)
    （该不等式针对原始平移量；后续非交叉重排与物理截断对极值的局部影响由测试如实报告。）
    """
    y = np.asarray(y_cal_day, dtype=float)
    n = int(y.size)
    if n < 20:
        raise ValueError("白天校准样本数必须 >= 20。")
    out: dict[float, float] = {}
    for q_key in sorted(quantile_preds_cal_day.keys()):
        tau = float(q_key)
        if not 0.0 < tau < 1.0:
            raise ValueError("分位水平必须位于 (0, 1) 内。")
        pred = np.asarray(quantile_preds_cal_day[q_key], dtype=float)
        if pred.shape != y.shape:
            raise ValueError("校准预测序列与校准标签长度必须一致。")
        resid = np.sort(y - pred)
        k = min(n, max(1, int(np.ceil(n * tau - 1e-12))))
        out[tau] = float(resid[k - 1])
    return out


def postprocess_quantile_dict(
    quantile_preds: Mapping[float, np.ndarray],
    is_night: Sequence[bool],
    capacity_kw: float,
) -> tuple[dict[float, np.ndarray], list[float]]:
    """对分位字典逐样本做非交叉重排（跨分位升序排序）、[0, cap] 截断与夜间锁 [0]。

    跨分位排序按升序重排后第 j 个位置不再保证等于原 tau_j 模型输出（这正是重排消除交叉的定义），
    因此本函数用于区间与 CDF 评估；未重排的原 Q50 点预测请直接对原 0.5 分位做物理后处理。
    """
    cap = float(capacity_kw)
    if cap <= 0.0:
        raise ValueError("capacity_kw 必须为正数。")
    norm_map = {float(k): np.asarray(v, dtype=float) for k, v in quantile_preds.items()}
    keys = sorted(norm_map.keys())
    if not keys:
        raise ValueError("分位字典不能为空。")
    mat = np.vstack([np.clip(norm_map[k], 0.0, cap) for k in keys])
    mat = np.sort(mat, axis=0)
    night = np.asarray(is_night, dtype=bool)
    if night.shape != (mat.shape[1],):
        raise ValueError("夜间掩码长度与预测样本数不一致。")
    mat[:, night] = 0.0
    return {k: mat[j] for j, k in enumerate(keys)}, keys


def quantile_cdf_values(
    x_values: Sequence[float],
    quantile_matrix_at_taus: np.ndarray,
    taus: Sequence[float],
    upper_bound: float,
    lower_bound: float = 0.0,
) -> np.ndarray:
    """由有序分位水平 taus 上的预测矩阵逐行线性插值估计有界支撑 [lower, upper] 上的 CDF F_hat(x)。

    功率 CDF 取 lower_bound=0, upper_bound=cap；带符号一阶差分（爬坡）ΔP 的物理支撑恰为
    [-cap, +cap]（因 P_t ∈ [0, cap]），故爬坡 CDF 取 lower_bound=-cap, upper_bound=cap。
    超出支撑区间的 x 由 np.interp 端点截断到 0 或 1，输出保证对 x 单调不减且位于 [0, 1]。

    向量化优化：一次性在二维矩阵上构造单调节点 ``nodes_x``，避免逐行拼接小数组；
    每行仅调用一次 C 层 ``np.interp`` 批量插值（结果与逐点调用逐位一致）。
    """
    q_mat = np.asarray(quantile_matrix_at_taus, dtype=float)
    xs = np.asarray(x_values, dtype=float)
    t_arr = np.asarray(taus, dtype=float)
    lo, hi = float(lower_bound), float(upper_bound)
    n, m = q_mat.shape
    if hi <= lo:
        raise ValueError("upper_bound 必须大于 lower_bound。")
    if xs.size != n or t_arr.size != m or m == 0:
        raise ValueError("x_values 长度、分位矩阵行数与 taus 长度必须匹配且非空。")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("taus 必须严格递增。")
    nodes_y = np.concatenate(([0.0], t_arr, [1.0]))
    q_clip = np.sort(np.clip(q_mat, lo, hi), axis=1)
    raw_nodes = np.empty((n, m + 2), dtype=float)
    raw_nodes[:, 0] = lo
    raw_nodes[:, 1:-1] = q_clip
    raw_nodes[:, -1] = hi
    nodes_all = np.maximum.accumulate(raw_nodes, axis=1)
    out = np.empty(n, dtype=float)
    for i in range(n):
        out[i] = np.interp(xs[i], nodes_all[i], nodes_y)
    return np.clip(out, 0.0, 1.0)


def expected_abs_deviation_survival_integral(
    quantile_matrix_at_taus: np.ndarray,
    taus: Sequence[float],
    lower_bound: float,
    upper_bound: float,
    n_grid: int = 2001,
) -> np.ndarray:
    """由带符号变量 CDF 用生存函数层蛋糕公式估计 E|X|：∫_0^{upper} [1−F(z)+F(−z)] dz。

    仅当被积变量支撑含于 [lower_bound, upper_bound] 且 upper_bound > 0 时成立（对功率爬坡 ΔP，
    支撑为 [−cap, +cap]，故 upper=cap 恰为最大可能绝对值）。返回非负数组，上限不超过 upper_bound。

    性能内核（与旧版数学与浮点运算逐位等价）：旧版对 n_grid 个网格点各调 2 次 ``quantile_cdf_values``，
    产生 ``2 * n * n_grid`` 次单行 ``np.interp`` Python 调用；本版利用 ``np.interp`` 对查询向量中
    各点独立二分插值的性质，每行仅 1 次批量插值同时求出全部 ``+z`` 与 ``-z`` 点，Python 调用数从
    ``O(n * n_grid)`` 降为 ``O(n)``。边界列约定（``surv[:,0]=1``、右端点按定义截断）与旧版完全一致。
    """
    lo, hi = float(lower_bound), float(upper_bound)
    if lo >= 0.0 or hi <= 0.0:
        raise ValueError("E|X| 积分要求支撑下界 lower_bound < 0 且上界 upper_bound > 0。")
    q_mat = np.asarray(quantile_matrix_at_taus, dtype=float)
    t_arr = np.asarray(taus, dtype=float)
    n, m = q_mat.shape
    if n == 0:
        return np.zeros(0, dtype=float)
    if hi <= lo or t_arr.size != m or m == 0 or np.any(np.diff(t_arr) <= 0.0):
        # Delegate validation to the shared CDF helper for exact error messages.
        quantile_cdf_values(np.zeros(n), q_mat, t_arr, hi, lo)
    zg = np.linspace(0.0, hi, int(n_grid))
    nodes_y = np.concatenate(([0.0], t_arr, [1.0]))
    q_clip = np.sort(np.clip(q_mat, lo, hi), axis=1)
    raw_nodes = np.empty((n, m + 2), dtype=float)
    raw_nodes[:, 0] = lo
    raw_nodes[:, 1:-1] = q_clip
    raw_nodes[:, -1] = hi
    nodes_all = np.maximum.accumulate(raw_nodes, axis=1)

    # One batched query vector per row: [0..hi grid for F(z), -hi..0 grid for F(-z) mirrored back].
    query_vec = np.concatenate((zg, -zg))
    cdf_mat = np.empty((n, query_vec.size), dtype=float)
    for i in range(n):
        cdf_mat[i] = np.interp(query_vec, nodes_all[i], nodes_y)

    f_pos = cdf_mat[:, : zg.size]
    f_neg = cdf_mat[:, zg.size :]  # -zg is already descending, so index j is exactly F(-zg[j])
    surv = np.clip(1.0 - f_pos + f_neg, 0.0, 1.0)
    surv[:, 0] = 1.0  # preserve legacy explicit boundary convention
    dz = hi / (zg.size - 1)
    weights = np.full(zg.size, dz)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return np.clip(surv @ weights, 0.0, hi)


def ks_uniformity_distance(pit_values: Sequence[float]) -> float:
    """计算 PIT 序列相对 Uniform(0,1) 的双侧 Kolmogorov–Smirnov 距离 D（纯 NumPy 闭式）。"""
    u = np.sort(np.asarray(pit_values, dtype=float))
    n = int(u.size)
    if n == 0:
        raise ValueError("PIT 序列不能为空。")
    if np.any(u < 0.0) or np.any(u > 1.0):
        raise ValueError("PIT 值必须位于 [0, 1] 区间内。")
    hi = np.arange(1, n + 1, dtype=float) / n
    lo = np.arange(0, n, dtype=float) / n
    return float(max(np.max(hi - u), np.max(u - lo)))


def quantile_ramp_probability(
    quantile_matrix_at_taus: np.ndarray,
    median_series: Sequence[float],
    taus: Sequence[float],
    capacity_kw: float,
    ramp_threshold_kw: float,
) -> np.ndarray:
    """由水平分位分布估计 P(|P_t − m_{t−1}| >= τ_r)，m_{t−1} 取前一小时预测中位数（非未来实测）。

    上行事件区间 [m+τ, cap] 与下行区间 [0, m−τ] 互不相交，概率严格可加：
    P_ramp = (1 − F_hat(m+τ)) + F_hat(m−τ)。第 0 小时无参考置 0。
    """
    q_mat = np.asarray(quantile_matrix_at_taus, dtype=float)
    p50 = np.asarray(median_series, dtype=float)
    n = q_mat.shape[0]
    if p50.size != n or float(ramp_threshold_kw) <= 0.0:
        raise ValueError("median_series 长度须与矩阵行数一致，且爬坡阈值须为正。")
    t_ref = p50[:-1]
    f_up = quantile_cdf_values(t_ref + float(ramp_threshold_kw), q_mat[1:], taus, capacity_kw, 0.0)
    f_dn = quantile_cdf_values(t_ref - float(ramp_threshold_kw), q_mat[1:], taus, capacity_kw, 0.0)
    out = np.zeros(n, dtype=float)
    out[1:] = np.clip(1.0 - f_up + f_dn, 0.0, 1.0)
    return out


def build_direct_ramp_features(
    dataset: pd.DataFrame,
    p50_day_ahead_kw: Sequence[float],
    capacity_kw: float,
    base_columns: Sequence[str],
) -> tuple[pd.DataFrame, list[str]]:
    """构造日前可知的直接爬坡建模特征（NWP 当期值、1h 差分与日前 P50 轨迹特征）。

    全部特征只依赖 NWP 预报序列与训练后 P50 模型在全日历上的外推值，不使用任何实测功率滞后项，
    因此在日前即可完整计算第 t 小时的爬坡风险特征，严格无未来信息。
    """
    cap = float(capacity_kw)
    if cap <= 0.0:
        raise ValueError("capacity_kw 必须为正数。")
    xb = dataset[list(base_columns)].astype(float)
    xd = xb.diff().fillna(0.0)
    xd.columns = [f"{c}_d1" for c in xb.columns]
    p50 = np.asarray(p50_day_ahead_kw, dtype=float)
    if p50.shape != (len(dataset),):
        raise ValueError("p50_day_ahead_kw 长度必须与数据集行数一致。")
    p50_prev = np.concatenate([[p50[0]], p50[:-1]])
    extra = pd.DataFrame(
        {
            "p50_cur_kw": p50,
            "p50_prev_kw": p50_prev,
            "p50_diff_kw": p50 - p50_prev,
            "rel_p50_diff": (p50 - p50_prev) / cap,
            "fc_cloudcover_abs_d1": np.abs(xb["fc_cloudcover"].diff().fillna(0.0).to_numpy()),
        },
        index=dataset.index,
    )
    full = pd.concat([xb, xd, extra], axis=1)
    return full, list(full.columns)


def _fit_hgb_quantile_deterministic(
    X_fit: pd.DataFrame,
    y_fit: np.ndarray,
    quantiles: Sequence[float],
    max_iter: int,
    learning_rate: float,
    max_leaf_nodes: int,
    random_state: int,
) -> dict[float, HistGradientBoostingRegressor]:
    """在 threadpool_limits(limits=1) 下拟合分位数 HGB，保证直方图梯度归约顺序固定、逐位可复现。

    OpenMP 多线程浮点求和不满足严格结合律，极小尾差可能在 boosting 分裂阈值近邻平局时放大；
    固定单线程直方图归约可保证同一模型在同一数据上跨分位组合、跨调用顺序得到逐位一致结果。
    """
    qs = sorted({float(q) for q in quantiles})
    if not qs or any(not 0.0 < q < 1.0 for q in qs):
        raise ValueError("分位水平必须位于 (0,1) 且非空。")
    models: dict[float, HistGradientBoostingRegressor] = {}
    with threadpool_limits(limits=1):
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
            m.fit(X_fit, y_fit)
            models[q] = m
    return models


def binary_event_prf1(true_event: Sequence[bool], pred_event: Sequence[bool]) -> dict[str, float | int]:
    """计算二值预警事件的 TP/FP/FN/TN、Precision、Recall、F1 与事件总数。"""
    t = np.asarray(true_event, dtype=bool)
    p = np.asarray(pred_event, dtype=bool)
    if t.shape != p.shape or t.size == 0:
        raise ValueError("真实事件与预测事件必须为等长非空布尔序列。")
    tp = int(np.sum(t & p))
    fp = int(np.sum(~t & p))
    fn = int(np.sum(t & ~p))
    tn = int(np.sum(~t & ~p))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "true_events": int(np.sum(t)),
        "pred_events": int(np.sum(p)),
    }


def select_f1_optimal_threshold(
    y_true_event: Sequence[bool],
    scores: Sequence[float],
    candidates: Sequence[float] | None = None,
) -> tuple[float, float]:
    """在验证集上以最大化 F1 为准则优选触发阈值（严格只用验证集；并列时取较大阈值）。"""
    t = np.asarray(y_true_event, dtype=bool)
    s = np.asarray(scores, dtype=float)
    if t.shape != s.shape or t.size == 0:
        raise ValueError("验证标签与验证分数必须等长且非空。")
    if candidates is None:
        cands = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 60)))
        cands = np.concatenate([cands, [float(np.max(cands)) + 1e-9]])
    else:
        cands = np.asarray(candidates, dtype=float)
        if cands.size == 0:
            raise ValueError("候选阈值不能为空。")
        cands = np.sort(np.unique(cands))[::-1]
    best_thr = float(cands[0])
    best_f1 = -1.0
    for thr in cands:
        f1 = float(binary_event_prf1(t, s >= thr)["f1"])
        if f1 > best_f1 + 1e-12:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, best_f1


def _rank_percentile(values: np.ndarray) -> np.ndarray:
    """纯 NumPy 平均秩百分位（处理并列值，返回 (0, 1] 区间），避免引入 scipy 依赖。"""
    s = np.asarray(values, dtype=float)
    n = s.size
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    sorted_s = s[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * ((i + 1) + j)
        i = j
    return ranks / n


def run_quantile_ramp_pit_benchmark(
    dataset: pd.DataFrame,
    phys: PhysicsParams,
    params: ModelParams,
    feature_mode: str = FEATURE_MODE_NWP,
    ramp_threshold_pct: float = 0.20,
    train_ratio: float = 0.8,
    max_iter: int = 200,
    quantiles: Sequence[float] = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95),
) -> dict[str, object]:
    """多分位校准（PIT/KS/可靠性）与直接爬坡分布建模跃迁概率预警一站式实测基准。

    返回 reliability_table、calibration_summary、ramp_table（6 策略统一口径，含阈值无关 PR-AUC、
    固定物理基线与消融对照）与 test_detail。内部断言 P50 固定物理阈值指标与上一轮 ramp_metrics
    一致（差 < 1e-12）。
    """
    qs = sorted({float(q) for q in quantiles} | {0.5})
    cols = feature_columns_for_mode(feature_mode)
    masks = split_time_series(dataset, train_ratio=float(train_ratio))
    tr, va, te = masks["train"], masks["val"], masks["test"]
    if int((va & ~dataset["is_night"].to_numpy(dtype=bool)).sum()) < 100 or int(te.sum()) < 200:
        raise ValueError("校准集白天样本需 >=100h 且测试集需 >=200h。")

    X = dataset[cols]
    y = dataset["y_true_kw"].to_numpy(dtype=float)
    night = dataset["is_night"].to_numpy(dtype=bool)
    cap = float(phys.ac_capacity_kw)
    lr, mln, seed = params.hgb_learning_rate, params.hgb_max_leaf_nodes, params.random_seed

    models = _fit_hgb_quantile_deterministic(
        X.loc[tr & ~night],
        y[tr & ~night],
        qs,
        max_iter,
        lr,
        mln,
        seed,
    )
    raw_preds = {q: m.predict(X) for q, m in models.items()}
    raw_mat_all = np.column_stack([raw_preds[q] for q in qs])
    cross_all = np.any(np.diff(raw_mat_all, axis=1) < -1e-9, axis=1)
    p50_raw = apply_physical_postprocess(raw_preds[0.5], night, cap)

    post_raw, t_sorted = postprocess_quantile_dict(raw_preds, night, cap)
    day_va = va & ~night
    offsets = calibrate_quantile_offsets(y[day_va], {k: post_raw[k][day_va] for k in t_sorted})
    post_cal, _ = postprocess_quantile_dict({k: post_raw[k] + offsets[k] for k in t_sorted}, night, cap)

    day_te = ~night[te]
    yt_te_day = y[te][day_te]
    q_mat_raw_day = np.column_stack([post_raw[k][te][day_te] for k in t_sorted])
    q_mat_cal_day = np.column_stack([post_cal[k][te][day_te] for k in t_sorted])
    pit_raw = quantile_cdf_values(yt_te_day, q_mat_raw_day, t_sorted, cap, 0.0)
    pit_cal = quantile_cdf_values(yt_te_day, q_mat_cal_day, t_sorted, cap, 0.0)

    rel_rows: list[dict[str, float]] = []
    pin_raw_sum = pin_cal_sum = 0.0
    for j, tau in enumerate(t_sorted):
        cov_raw = float(np.mean(yt_te_day <= q_mat_raw_day[:, j]))
        cov_cal = float(np.mean(yt_te_day <= q_mat_cal_day[:, j]))
        pl_raw = pinball_loss(yt_te_day, q_mat_raw_day[:, j], tau)
        pl_cal = pinball_loss(yt_te_day, q_mat_cal_day[:, j], tau)
        pin_raw_sum += pl_raw
        pin_cal_sum += pl_cal
        rel_rows.append(
            {
                "名义分位tau": tau,
                "原始白天经验覆盖": cov_raw,
                "校准后白天经验覆盖": cov_cal,
                "原始覆盖绝对误差": abs(cov_raw - tau),
                "校准后覆盖绝对误差": abs(cov_cal - tau),
                "原始白天Pinball_kW": pl_raw,
                "校准后白天Pinball_kW": pl_cal,
                "校准偏移delta_kW": offsets[tau],
            }
        )
    rel_table = pd.DataFrame(rel_rows)
    ks_raw, ks_cal = ks_uniformity_distance(pit_raw), ks_uniformity_distance(pit_cal)
    n_better_cov = int((rel_table["校准后覆盖绝对误差"] < rel_table["原始覆盖绝对误差"]).sum())
    err_raw_mean = float(rel_table["原始覆盖绝对误差"].mean())
    err_cal_mean = float(rel_table["校准后覆盖绝对误差"].mean())
    pin_raw_mean = pin_raw_sum / len(t_sorted)
    pin_cal_mean = pin_cal_sum / len(t_sorted)
    cal_summary = {
        "n_daytime_test": int(yt_te_day.size),
        "daytime_zero_target_share_pct": float(np.mean(yt_te_day <= 1e-6) * 100.0),
        "raw_quantile_crossing_share_all_pct": float(np.mean(cross_all) * 100.0),
        "raw_quantile_crossing_share_daylight_pct": float(np.mean(cross_all[~night]) * 100.0),
        "pit_ks_raw": ks_raw,
        "pit_ks_calibrated": ks_cal,
        "mean_abs_quantile_coverage_err_raw": err_raw_mean,
        "mean_abs_quantile_coverage_err_calibrated": err_cal_mean,
        "mean_abs_err_reduction_pct": (err_raw_mean - err_cal_mean) / max(err_raw_mean, 1e-12) * 100.0,
        "n_quantiles_with_lower_coverage_error": n_better_cov,
        "n_quantiles_total": len(t_sorted),
        "mean_daytime_pinball_raw_kw": pin_raw_mean,
        "mean_daytime_pinball_calibrated_kw": pin_cal_mean,
        "mean_daytime_pinball_change_pct": (pin_cal_mean - pin_raw_mean) / pin_raw_mean * 100.0,
        "max_quantile_offset_abs_kw": float(max(abs(v) for v in offsets.values())),
    }

    # 直接对一阶差分目标 ΔP_t 建分位模型（训练对 t 与 t−1 同在训练块，杜绝跨切分边界泄漏）
    X_ramp, ramp_cols = build_direct_ramp_features(dataset, p50_raw, cap, cols)
    y_ramp = y - np.concatenate([[y[0]], y[:-1]])
    idx_all = np.arange(len(dataset))
    idx_tr = idx_all[tr]
    idx_tr = idx_tr[(idx_tr > 0) & tr[idx_tr - 1]]
    ramp_models = _fit_hgb_quantile_deterministic(
        X_ramp.iloc[idx_tr][ramp_cols],
        y_ramp[idx_tr],
        qs,
        max_iter,
        lr,
        mln,
        seed,
    )
    r_qmat = np.column_stack([ramp_models[q].predict(X_ramp[ramp_cols]) for q in t_sorted])
    thr = float(ramp_threshold_pct) * cap
    s_direct_prob = np.clip(
        1.0
        - quantile_cdf_values(np.full(len(y), thr), r_qmat, t_sorted, cap, -cap)
        + quantile_cdf_values(np.full(len(y), -thr), r_qmat, t_sorted, cap, -cap),
        0.0,
        1.0,
    )
    s_direct_eabs = expected_abs_deviation_survival_integral(r_qmat, t_sorted, -cap, cap, n_grid=201)

    pers_all = np.nan_to_num(dataset["power_lag_24"].to_numpy(dtype=float), nan=0.0)
    dt_te = np.diff(y[te])
    up_te, dn_te = dt_te >= thr, dt_te <= -thr
    y_event_te = up_te | dn_te

    s_p50_va = np.abs(np.diff(p50_raw[va]))
    s_p50_te = np.abs(np.diff(p50_raw[te]))
    s_pers_va = np.abs(np.diff(pers_all[va]))
    s_pers_te = np.abs(np.diff(pers_all[te]))
    y_event_va = np.abs(np.diff(y[va])) >= thr

    q_mat_level_raw = np.column_stack([raw_preds[k] for k in t_sorted])
    s_level_prob_all = quantile_ramp_probability(q_mat_level_raw, p50_raw, t_sorted, cap, thr)
    s_prob_va, s_prob_te = s_direct_prob[va][1:], s_direct_prob[te][1:]

    # 融合权重 α 在验证集上按 PR-AUC 优选并记录网格结果（若 α=1.0 则说明验证集独立偏好纯直接概率）
    alpha_grid = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    best_alpha, best_val_ap = 0.5, -1.0
    alpha_grid_ap: dict[str, float] = {}
    for a in alpha_grid:
        sv = a * _rank_percentile(s_prob_va) + (1.0 - a) * _rank_percentile(s_p50_va)
        ap_v = float(average_precision_score(y_event_va, sv)) if int(np.sum(y_event_va)) > 0 else 0.0
        alpha_grid_ap[f"{a:.1f}"] = ap_v
        if ap_v > best_val_ap + 1e-12:
            best_val_ap, best_alpha = ap_v, float(a)

    specs: list[tuple[str, str, np.ndarray, np.ndarray, float | None]] = [
        ("24h持续法幅值(固定物理阈值)", "功率幅值差分_kW", s_pers_va, s_pers_te, thr),
        ("HGB-P50差分幅值(固定物理阈值, 上轮基线)", "功率幅值差分_kW", s_p50_va, s_p50_te, thr),
        ("24h持续法幅值(验证集优选阈值消融)", "功率幅值差分_kW", s_pers_va, s_pers_te, None),
        ("HGB-P50差分幅值(验证集优选阈值消融)", "功率幅值差分_kW", s_p50_va, s_p50_te, None),
        (
            "水平分位概率触发(验证集优选阈值, 消融)",
            "事件概率_0到1",
            s_level_prob_all[va][1:],
            s_level_prob_all[te][1:],
            None,
        ),
        ("直接爬坡分位概率触发(验证集优选阈值)", "事件概率_0到1", s_prob_va, s_prob_te, None),
    ]
    ramp_rows: list[dict[str, object]] = []
    test_flags: dict[str, np.ndarray] = {}
    for name, scale, sv, ste, fixed_thr in specs:
        if fixed_thr is None:
            sel_thr, val_f1 = select_f1_optimal_threshold(y_event_va, sv)
            rule = "验证集F1优选阈值"
        else:
            sel_thr = float(fixed_thr)
            val_f1 = float(binary_event_prf1(y_event_va, sv >= sel_thr)["f1"])
            rule = f"固定物理阈值({thr:.1f}kW)"
        pred_flag = ste >= sel_thr
        met = binary_event_prf1(y_event_te, pred_flag)
        up_r = float(np.sum(pred_flag & up_te) / np.sum(up_te)) if int(np.sum(up_te)) > 0 else 0.0
        dn_r = float(np.sum(pred_flag & dn_te) / np.sum(dn_te)) if int(np.sum(dn_te)) > 0 else 0.0
        ap = float(average_precision_score(y_event_te, ste)) if int(np.sum(y_event_te)) > 0 else 0.0
        ramp_rows.append(
            {
                "爬坡策略": name,
                "分数口径": scale,
                "阈值规则": rule,
                "优选阈值": sel_thr,
                "验证集F1": val_f1,
                "PR_AUC平均精度": ap,
                "测试集Precision": met["precision"],
                "测试集Recall": met["recall"],
                "测试集F1": met["f1"],
                "上行Recall": up_r,
                "下行Recall": dn_r,
                "TP": met["tp"],
                "FP": met["fp"],
                "FN": met["fn"],
                "预警事件数": met["pred_events"],
                "真实事件数": met["true_events"],
            }
        )
        test_flags[name] = pred_flag.astype(int)
    ramp_table = pd.DataFrame(ramp_rows)

    rm_p50_ref = ramp_metrics(y[te], p50_raw[te], cap, ramp_threshold_pct)
    row_p50_fixed = ramp_rows[1]
    crosscheck_diff = max(
        abs(float(row_p50_fixed["测试集Recall"]) - float(rm_p50_ref["event_recall"])),
        abs(float(row_p50_fixed["测试集F1"]) - float(rm_p50_ref["event_f1"])),
        abs(float(row_p50_fixed["测试集Precision"]) - float(rm_p50_ref["event_precision"])),
    )
    if crosscheck_diff > 1e-12:
        raise ArithmeticError(f"P50 固定阈值爬坡指标与上一轮 ramp_metrics 不一致：{crosscheck_diff}")

    ts_test = dataset.loc[te, "timestamp"].to_numpy()
    detail = pd.DataFrame(
        {
            "timestamp": ts_test,
            "is_night": night[te],
            "y_true_kw": y[te],
            "p50_raw_kw": p50_raw[te],
            "p50_rearranged_kw": post_raw[0.5][te],
            "band_lo_cal_kw": post_cal[t_sorted[0]][te],
            "band_hi_cal_kw": post_cal[t_sorted[-1]][te],
            "direct_prob_ramp": s_direct_prob[te],
            "expected_abs_ramp_kw": s_direct_eabs[te],
        }
    )
    return {
        "quantiles": t_sorted,
        "max_iter": int(max_iter),
        "ramp_threshold_kw": thr,
        "best_ensemble_alpha": best_alpha,
        "best_ensemble_val_pr_auc": best_val_ap,
        "val_alpha_grid_pr_auc": alpha_grid_ap,
        "reliability_table": rel_table,
        "calibration_summary": cal_summary,
        "ramp_table": ramp_table,
        "crosscheck_p50_fixed_threshold_max_diff_vs_baseline": float(crosscheck_diff),
        "test_detail": detail,
        "test_flags": test_flags,
        "offsets_daylight_cal": {str(k): float(v) for k, v in offsets.items()},
    }
