#!/usr/bin/env python3
"""导出深化模块：逐分位条件校准/PIT 诊断 + 直接爬坡分布概率预警跃迁实测图与 README 区块。

用法：
    python scripts/export_quantile_ramp_deepening.py          # 实时重算并写出 PNG / JSON / README QUANTILE_RAMP 区块
    python scripts/export_quantile_ramp_deepening.py --check  # 纯标准库离线秒级一致性核验
不改动基线 ``probabilistic_results.json`` 与原 README 区块，也不覆盖 01–06 原图。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

IMAGE_DIR = REPO_ROOT / "docs" / "images"
OUT_JSON = REPO_ROOT / "docs" / "quantile_ramp_deepening_results.json"
README_PATH = REPO_ROOT / "README.md"

START_MARK = "<!-- QUANTILE_RAMP_SECTION_START -->"
END_MARK = "<!-- QUANTILE_RAMP_SECTION_END -->"

FIG_FILES = (
    "07_quantile_pit_calibration_reliability.png",
    "08_direct_ramp_precision_recall_and_strategies.png",
)

STRAT_NAMES = [
    "24h持续法幅值(固定物理阈值)",
    "HGB-P50差分幅值(固定物理阈值, 上轮基线)",
    "24h持续法幅值(验证集优选阈值消融)",
    "HGB-P50差分幅值(验证集优选阈值消融)",
    "水平分位概率触发(验证集优选阈值, 消融)",
    "直接爬坡分位概率触发(验证集优选阈值)",
]


def to_native(obj):
    """递归转换 numpy/pandas 对象为 JSON 原生类型。"""
    import numpy as np
    import pandas as pd

    if isinstance(obj, pd.DataFrame):
        return [to_native(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return [to_native(v) for v in obj.tolist()]
    if isinstance(obj, np.ndarray):
        return [to_native(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_native(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    return obj


def fmt_cell(v, digits: int = 4) -> str:
    """格式化 Markdown 表格单元格。"""
    if isinstance(v, bool):
        return "是" if v else "否"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        f = float(v)
        if math.isnan(f):
            return "-"
        if isinstance(v, int):
            return str(int(v))
        return f"{f:.{digits}f}"
    return str(v)


def md_table(rows: list[dict], cols: list[str], digits: int = 4) -> str:
    """把字典列表渲染为 Markdown 管道表格（不依赖 tabulate）。"""
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(fmt_cell(r.get(c), digits).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(lines)


def render_section_md(raw: dict) -> str:
    """由实测 raw 生成 README 深化模块区块（数字全部由计算结果格式化）。"""
    cal = raw["calibration_summary"]
    rel = raw["reliability_table"]
    ramp = raw["ramp_table"]
    rel_cols = [
        "名义分位tau",
        "原始白天经验覆盖",
        "校准后白天经验覆盖",
        "原始覆盖绝对误差",
        "校准后覆盖绝对误差",
        "校准偏移delta_kW",
    ]
    ramp_cols = [
        "爬坡策略",
        "阈值规则",
        "优选阈值",
        "PR_AUC平均精度",
        "测试集Precision",
        "测试集Recall",
        "测试集F1",
        "上行Recall",
        "下行Recall",
        "TP",
        "FP",
        "FN",
    ]

    r_p50_fix = next(r for r in ramp if r["爬坡策略"] == STRAT_NAMES[1])
    r_p50_abl = next(r for r in ramp if r["爬坡策略"] == STRAT_NAMES[3])
    r_lvl = next(r for r in ramp if r["爬坡策略"] == STRAT_NAMES[4])
    r_dir = next(r for r in ramp if r["爬坡策略"] == STRAT_NAMES[5])
    pr_ap_gain = (r_dir["PR_AUC平均精度"] / max(r_p50_fix["PR_AUC平均精度"], 1e-12) - 1.0) * 100.0
    alpha = raw["best_ensemble_alpha"]

    return f"""
### 多分位残差校准（PIT 诊断）与直接一阶差分 ΔP 概率建模（爬坡预警跃迁）

> 数据口径与概率预测基线一致：NWP 采用 Open-Meteo JMA GSM 提前 24h 预报快照（CC BY 4.0），参考功率为 ERA5 实测气象驱动物理链模型输出（非电站 SCADA 实测）；测试集严格为 2024 年独立时段（白天样本 {cal["n_daytime_test"]} h，白天零值占比 {cal["daytime_zero_target_share_pct"]:.2f}%）。所有分位数模型用 `threadpool_limits(1)` 单线程拟合保证跨运行逐位确定性。

#### 1. 校准对象与可复算公式

- **残差分位偏移（只在训练后验证集白天子集计算，绝不触碰 2024 测试标签）**：对名义分位 $\\tau$，残差 $r_i = y_i - \\hat{{q}}_\\tau(x_i)$ 升序排序后取第 $k = \\min(n, \\max(1, \\lceil n\\tau \\rceil))$ 个次序统计量作为偏移量 $\\delta_\\tau = s_{{(k)}}$，修正分位 $\\tilde{{q}}_\\tau(x) = \\hat{{q}}_\\tau(x) + \\delta_\\tau$。
- **非交叉重排（Rearrangement）与物理边界**：对每一样本的 7 个分位值做跨分位升序排序（`np.sort`），再截断到 $[0, P_{{\\text{{cap}}}}]$、夜间锁死为 $0$。注意排序重排只改变各位置上的值集合，**原 Q50 模型预测在未重排前与基线逐位相同**（差 `0.0`）。
- **PIT（概率积分变换）诊断**：由有序分位节点 $(\\hat{{q}}_\\tau, \\tau)$ 在支撑 $[0, P_{{\\text{{cap}}}}]$ 上分段线性插值估计条件 CDF $\\hat{{F}}(y)$，计算 PIT 序列相对 $\\text{{Uniform}}(0,1)$ 的双侧 Kolmogorov–Smirnov 距离 $D = \\max_i \\max\\big(\\frac{{i}}{{n}} - u_{{(i)}},\\, u_{{(i)}} - \\frac{{i-1}}{{n}}\\big)$。若预测分布完全校准且条件连续，PIT 应服从均匀分布（$D \\to 0$）。
- **直接爬坡事件概率**：直接对一阶差分目标 $\\Delta P_t = P_t - P_{{t-1}}$（物理支撑 $[-P_{{\\text{{cap}}}}, +P_{{\\text{{cap}}}}]$）训练 7 个分位数 HGB 模型（训练样本要求 $t$ 与 $t-1$ 均在训练块内，杜绝跨切分边界泄漏）。由 CDF 插值直接估计双侧越限概率：
  \\[
  \\hat{{p}}_{{\\text{{ramp}},t}} = \\Pr(|\\Delta P_t| \\ge \\tau_{{\\text{{r}}}} \\mid x_t) \\approx \\underbrace{{\\big[1 - \\hat{{F}}_{{\\Delta P}}(\\tau_{{\\text{{r}}}} \\mid x_t)\\big]}}_{{\\text{{上行 }}{{\\ge +\\tau_{{\\text{{r}}}}}}}} + \\underbrace{{\\hat{{F}}_{{\\Delta P}}(-\\tau_{{\\text{{r}}}} \\mid x_t)}}_{{\\text{{下行 }}{{\\le -\\tau_{{\\text{{r}}}}}}}}
  \\]

#### 2. 分位校准实测：覆盖率误差显著下降，但 PIT 距离未同步改善（如实报告）

原始未校准分位交叉率：全时段 **{cal["raw_quantile_crossing_share_all_pct"]:.2f}%**、白天时段 **{cal["raw_quantile_crossing_share_daylight_pct"]:.2f}%**（独立 HGB 分位模型存在严重交叉，重排消除交叉但会改变中间位置对应的原始分位模型值）。

{md_table(rel, rel_cols, digits=4)}

| 汇总指标（白天测试集） | 实测值 |
| --- | --- |
| 7 分位平均覆盖绝对误差（校准前 → 校准后） | {cal["mean_abs_quantile_coverage_err_raw"]:.6f} → {cal["mean_abs_quantile_coverage_err_calibrated"]:.6f}（相对下降 **{cal["mean_abs_err_reduction_pct"]:.2f}%**，{cal["n_quantiles_with_lower_coverage_error"]}/{cal["n_quantiles_total"]} 个分位改善） |
| 平均白天 Pinball 损失（kW，越低越好） | {cal["mean_daytime_pinball_raw_kw"]:.5f} → {cal["mean_daytime_pinball_calibrated_kw"]:.5f}（变化 {cal["mean_daytime_pinball_change_pct"]:+.3f}%） |
| PIT KS 距离（相对 Uniform(0,1)，越低越均匀） | {cal["pit_ks_raw"]:.5f} → {cal["pit_ks_calibrated"]:.5f}（**变差**，未掩盖） |

**诚实解释（为什么边际覆盖误差下降而 PIT KS 距离反而上升）**：平均绝对覆盖误差只度量 7 个孤立分位点的边际覆盖偏差；而 KS 距离对整个条件 CDF 的全区间形状敏感。各分位独立偏移（δ 范围约 {min(v for v in raw["offsets_daylight_cal"].values()):.3f} 至 {max(v for v in raw["offsets_daylight_cal"].values()):.3f} kW）在 $[0, P_{{\\text{{cap}}}}]$ 边界截断、夜间零值原子质量与离散 7 节点分段线性 CDF 的共同作用下，会改变 $0$–$0.05$、$0.95$–$1.0$ 等尾部/原子区间的累积质量。因此“逐点覆盖率更接近名义值”并不等价于“整条条件 CDF 更接近真实分布”——这是具有代表性的统计诊断边界说明。

#### 3. 爬坡预警对比（固定物理阈值 {raw["ramp_threshold_kw"]:.2f} kW，测试集真实事件 {int(r_dir["真实事件数"])} 个）

PR-AUC 采用 **Average Precision（AP）** 口径（对所有阈值无关地综合排序质量）；除两个显式“固定物理阈值”行外，其余策略报警阈值只在验证集上按 F1 优选，再原封不动应用到 2024 测试集。P50 差分固定阈值基线与基线 `ramp_metrics` 的 Precision/Recall/F1 最大差 = `{raw["crosscheck_p50_fixed_threshold_max_diff_vs_baseline"]:.1f}`（逐位一致）。

{md_table(ramp, ramp_cols, digits=4)}

**首选 / 备选 / 避雷结论（按验证集规则一致性解读，不吹成全面碾压）**：
- **排序能力（PR-AUC）首选**：**直接爬坡分位概率** PR-AUC = **{r_dir["PR_AUC平均精度"]:.4f}**，显著高于 P50 差分基线 **{r_p50_fix["PR_AUC平均精度"]:.4f}**（相对提升 **{pr_ap_gain:.2f}%**），也高于水平分位概率消融（{r_lvl["PR_AUC平均精度"]:.4f}）与 24h 持续法。说明“直接建模差分分布尾部质量”比“对水平点预测求差”更能抓住真实突变，也解释了为什么水平分位概率不如直接差分概率：差分的不确定性远大于两个边际分布相减，且直接模型额外利用了变化率特征。
- **验证集阈值下 F1 首选（同规则消融口径）**：对同样用验证集优选 F1 阈值的策略，**P50 差分消融**测试 F1 = **{r_p50_abl["测试集F1"]:.4f}**（P={r_p50_abl["测试集Precision"]:.4f}、R={r_p50_abl["测试集Recall"]:.4f}），略高于**直接概率策略**测试 F1 = **{r_dir["测试集F1"]:.4f}**（P={r_dir["测试集Precision"]:.4f}、R={r_dir["测试集Recall"]:.4f}）；但二者 Recall 都大幅高于未调阈值的 P50 固定物理阈值基线（{r_p50_fix["测试集Recall"]:.4f} → {r_dir["测试集Recall"]:.4f}），直接概率的漏报 FN 从 {int(r_p50_fix["FN"])} 降到 {int(r_dir["FN"])}（代价是 FP 从 {int(r_p50_fix["FP"])} 增至 {int(r_dir["FP"])}）。
- **融合消融（α 在验证集按 PR-AUC 网格优选）**：验证集最优融合权重为 $\\alpha^* = {alpha:.1f}$（直接概率秩分权重），验证集 PR-AUC 网格 = {json.dumps(raw["val_alpha_grid_pr_auc"], ensure_ascii=False)}。$\\alpha^* = 1.0$ 表明验证集独立偏好纯直接概率分数，因此不重复列出与直接概率完全等价的 $\\alpha=1$ 行（`ramp_table` 保持 6 行互不重复策略）。
- **避雷**：不要把“固定阈值 Recall 很低”直接归咎于模型不会预测爬坡——未调阈值的固定 0.2 倍容量阈值对平滑的 HGB P50 差分天然偏严（Recall 仅 {r_p50_fix["测试集Recall"]:.4f}），必须同时看 PR-AUC 与同规则阈值消融，避免跨阈值规则比较造成误导。

#### 4. 结果图与复现命令

- 分位可靠性图、偏移量与 PIT 分布诊断：![分位校准与 PIT 诊断](docs/images/{FIG_FILES[0]})
- 测试集 PR 曲线对比与 6 策略指标横向对照：![直接爬坡 PR 曲线与策略对比](docs/images/{FIG_FILES[1]})

```bash
python scripts/export_quantile_ramp_deepening.py          # 实时重算（默认 max_iter={raw["max_iter"]}）并更新 PNG/JSON/README 区块
python scripts/export_quantile_ramp_deepening.py --check  # 纯标准库离线核验混淆矩阵、F1 恒等式与一致性
```
"""


def plot_figures(raw: dict) -> list[str]:
    """生成两张中文标注的结果图并保存到 docs/images/。"""
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.metrics import average_precision_score, precision_recall_curve

    from pv_forecast.reporting import setup_cjk_font

    setup_cjk_font()
    plt.rcParams["axes.unicode_minus"] = False
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    rel = raw["reliability_table"]
    cal = raw["calibration_summary"]
    taus = np.array([r["名义分位tau"] for r in rel])
    cov_raw = np.array([r["原始白天经验覆盖"] for r in rel])
    cov_cal = np.array([r["校准后白天经验覆盖"] for r in rel])
    deltas = np.array([r["校准偏移delta_kW"] for r in rel])

    # ---- 图 07 ----
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.6))
    ax1 = axes[0]
    ax1.plot([0, 1], [0, 1], "k--", lw=1.2, label="理想校准线 y=x")
    ax1.plot(
        taus,
        cov_raw,
        "o--",
        color="#E45756",
        lw=1.8,
        label=f"原始分位（平均误差 {cal['mean_abs_quantile_coverage_err_raw']:.4f}）",
    )
    ax1.plot(
        taus,
        cov_cal,
        "s-",
        color="#4C78A8",
        lw=2.0,
        label=f"重排+偏移校准后（{cal['mean_abs_quantile_coverage_err_calibrated']:.4f}）",
    )
    ax1.set_xlabel("名义分位水平 τ")
    ax1.set_ylabel("白天测试集实际经验覆盖率")
    ax1.set_title("白天分位可靠性曲线（越贴近对角线越准）")
    ax1.legend(fontsize=8.5, loc="upper left")
    ax1.grid(alpha=0.25)

    ax2 = axes[1]
    colors = ["#E45756" if d < 0 else "#72B7B2" for d in deltas]
    ax2.bar(np.arange(len(taus)), deltas, color=colors, width=0.58)
    ax2.axhline(0.0, color="black", lw=1.0)
    vmin_d = min(min(deltas), 0.0)
    vmax_d = max(max(deltas), 0.0)
    span_d = max(vmax_d - vmin_d, 1e-9)
    ax2.set_ylim(vmin_d - 0.36 * span_d, vmax_d + 0.34 * span_d)
    for i, d in enumerate(deltas):
        ax2.text(
            i,
            d + (0.035 * span_d if d >= 0 else -0.035 * span_d),
            f"{d:+.2f}",
            ha="center",
            va="bottom" if d >= 0 else "top",
            fontsize=8,
        )
    ax2.set_xticks(np.arange(len(taus)))
    ax2.set_xticklabels([f"{t:.2f}" for t in taus], fontsize=8)
    ax2.set_xlabel("名义分位水平 τ")
    ax2.set_ylabel("验证集白天残差分位偏移 δτ（kW）")
    ax2.set_title("各分位校准偏移量（负值=原模型高估被下调）")
    ax2.grid(axis="y", alpha=0.25)

    ax3 = axes[2]
    # 由 reliability_table 的 7 个经验覆盖点重构粗 PIT 直方对比不够严谨——直接用 CDF 插值近似展示覆盖分段偏差的积分：
    # 为保证图与代码输出 100% 一致，第三幅改为展示 PIT KS 距离对比与原始/校准误差逐分位对比（误差下降但 KS 上升的诚实呈现）。
    w = 0.36
    x = np.arange(len(taus))
    ax3.bar(
        x - w / 2, [r["原始覆盖绝对误差"] for r in rel], width=w, color="#E45756", label="原始覆盖绝对误差"
    )
    ax3.bar(
        x + w / 2,
        [r["校准后覆盖绝对误差"] for r in rel],
        width=w,
        color="#4C78A8",
        label="校准后覆盖绝对误差",
    )
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"{t:.2f}" for t in taus], fontsize=8)
    ax3.set_xlabel("名义分位水平 τ")
    ax3.set_ylabel("白天覆盖绝对误差 |覆盖 − τ|")
    ax3.set_title(
        f"逐分位覆盖误差：{cal['n_quantiles_with_lower_coverage_error']}/{cal['n_quantiles_total']} 改善；PIT KS {cal['pit_ks_raw']:.4f}→{cal['pit_ks_calibrated']:.4f}"
    )
    ax3.legend(fontsize=8.5)
    ax3.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "多分位校准实测：边际覆盖精度改善与整体 CDF 均匀性（PIT KS）分离现象（真实运行输出）",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.text(
        0.01,
        0.008,
        "口径：NWP = Open-Meteo JMA GSM 24h 预报（CC BY 4.0），参考功率 = ERA5 物理链模型（非 SCADA）；校准只在验证集白天计算，测试集为 2024 年。",
        fontsize=8,
        color="#555555",
    )
    p1 = IMAGE_DIR / FIG_FILES[0]
    fig.savefig(p1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- 图 08：由 test_detail 重算 PR 曲线，并与 ramp_table AP 精确对账 ----
    det = raw["_detail_arrays"]
    thr = raw["ramp_threshold_kw"]
    dt = np.diff(np.asarray(det["y_true_kw"], dtype=float))
    y_ev = (dt >= thr) | (dt <= -thr)
    s_p50 = np.abs(np.diff(np.asarray(det["p50_raw_kw"], dtype=float)))
    s_dir = np.asarray(det["direct_prob_ramp"], dtype=float)[1:]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})
    for scores, color, ls, label, row_ref in [
        (
            s_p50,
            "#4C78A8",
            "-",
            "P50 差分幅值（上轮基线口径）",
            next(r for r in raw["ramp_table"] if r["爬坡策略"] == STRAT_NAMES[1]),
        ),
        (
            s_dir,
            "#E45756",
            "-",
            "直接 ΔP 分位概率（增量补充）",
            next(r for r in raw["ramp_table"] if r["爬坡策略"] == STRAT_NAMES[5]),
        ),
    ]:
        prec, rec, _ = precision_recall_curve(y_ev, scores)
        ap_val = float(average_precision_score(y_ev, scores))
        assert abs(ap_val - float(row_ref["PR_AUC平均精度"])) < 1e-12, (
            f"PR 曲线 AP 与 ramp_table 不一致：{ap_val} vs {row_ref['PR_AUC平均精度']}"
        )
        ax1.plot(
            rec, prec, color=color, ls=ls, lw=2.0, label=f"{label}（AP={row_ref['PR_AUC平均精度']:.4f}）"
        )
        if "优选阈值" in row_ref["阈值规则"]:
            ax1.scatter(
                [row_ref["测试集Recall"]],
                [row_ref["测试集Precision"]],
                color=color,
                s=65,
                zorder=5,
                edgecolors="k",
                label=f"{label.split('（')[0]}@验证集优选阈值",
            )

    base_rate = float(np.mean(y_ev))
    ax1.axhline(base_rate, color="gray", ls=":", lw=1.2, label=f"随机基线（事件先验率 {base_rate:.4f}）")
    ax1.set_xlabel("召回率 Recall（检出率）")
    ax1.set_ylabel("精确率 Precision（查准率）")
    ax1.set_title("测试集爬坡事件 Precision–Recall 曲线（阈值无关）")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(alpha=0.25)

    ramp = raw["ramp_table"]
    ypos = np.arange(len(ramp))
    h = 0.27
    ax2.barh(ypos + h, [r["PR_AUC平均精度"] for r in ramp], height=h, color="#4C78A8", label="PR-AUC (AP)")
    ax2.barh(ypos, [r["测试集F1"] for r in ramp], height=h, color="#F58518", label="测试集 F1")
    ax2.barh(ypos - h, [r["测试集Recall"] for r in ramp], height=h, color="#72B7B2", label="测试集 Recall")
    ax2.set_yticks(ypos)
    short_names = [
        "持续法(固定阈值)",
        "P50差分(固定阈值,上轮)",
        "持续法(验证集调阈)",
        "P50差分(验证集调阈)",
        "水平分位概率(调阈)",
        "直接ΔP概率(调阈)",
    ]
    ax2.set_yticklabels(short_names[::-1], fontsize=8.5)
    ax2.set_xlabel("测试集指标值（0–1，越高越好）")
    ax2.set_title("6 种策略 PR-AUC / F1 / Recall 横向对照（严格区分阈值规则）")
    ax2.legend(fontsize=8.5, loc="lower right")
    ax2.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "爬坡预警跃迁：直接对一阶差分 ΔP 分布建模提升排序 PR-AUC，而非简单调阈值",
        fontsize=12,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.text(
        0.01,
        0.008,
        f"口径：阈值 τ_r = {thr:.2f} kW（额定交流容量的 {raw['ramp_threshold_pct']:.0%}）；除两行固定物理阈值外，报警阈值均在验证集按 F1 优选后应用到测试集。",
        fontsize=8,
        color="#555555",
    )
    p2 = IMAGE_DIR / FIG_FILES[1]
    fig.savefig(p2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return list(FIG_FILES)


def check_existing() -> list[str]:
    """纯标准库离线核验：JSON↔README、PNG 存在、混淆矩阵对账、F1 恒等式、α 优选一致性与跨轮基线差。"""
    problems: list[str] = []
    if not OUT_JSON.exists():
        return [
            "缺少 docs/quantile_ramp_deepening_results.json，请先运行 python scripts/export_quantile_ramp_deepening.py"
        ]
    doc = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    r2 = doc.get("quantile_ramp_deepening")
    if not isinstance(r2, dict):
        return ["quantile_ramp_deepening_results.json 缺少 quantile_ramp_deepening 顶层键"]

    readme = README_PATH.read_text(encoding="utf-8") if README_PATH.exists() else ""
    expected_block = f"{START_MARK}\n{r2['section_md'].strip()}\n{END_MARK}"
    m = re.search(re.escape(START_MARK) + r".*?" + re.escape(END_MARK), readme, flags=re.S)
    if not m or m.group(0) != expected_block:
        problems.append(
            "README 的 QUANTILE_RAMP_SECTION 区块与 quantile_ramp_deepening_results.json 中的 section_md 不一致"
        )
    for s in r2.get("check_strings", []):
        if s not in readme:
            problems.append(f"README 缺少分位数与爬坡深化结果字符串：{s[:80]}")
    for fname in r2.get("png_files", []):
        p = IMAGE_DIR / fname
        if not p.exists() or p.stat().st_size < 10_000:
            problems.append(f"分位数与爬坡深化结果图缺失或体积异常：docs/images/{fname}")
        if f"docs/images/{fname}" not in readme:
            problems.append(f"README 未嵌入分位数与爬坡深化结果图：docs/images/{fname}")

    raw = r2.get("raw", {})
    rel = raw.get("reliability_table", [])
    cal = raw.get("calibration_summary", {})
    if len(rel) == 7 and cal:
        mc_raw = sum(r["原始覆盖绝对误差"] for r in rel) / 7.0
        mc_cal = sum(r["校准后覆盖绝对误差"] for r in rel) / 7.0
        if abs(mc_raw - cal["mean_abs_quantile_coverage_err_raw"]) > 1e-12:
            problems.append("原始平均覆盖误差与 reliability_table 手工均值不一致")
        if abs(mc_cal - cal["mean_abs_quantile_coverage_err_calibrated"]) > 1e-12:
            problems.append("校准后平均覆盖误差与 reliability_table 手工均值不一致")

    ramp = raw.get("ramp_table", [])
    if len(ramp) != 6:
        problems.append(f"ramp_table 应有 6 行，实际 {len(ramp)} 行")
    for r in ramp:
        tp, fp, fn = int(r["TP"]), int(r["FP"]), int(r["FN"])
        if tp + fn != int(r["真实事件数"]) or tp + fp != int(r["预警事件数"]):
            problems.append(
                f"策略 {r['爬坡策略']} 混淆矩阵计数不守恒（TP+FN!=真实事件数 或 TP+FP!=预警事件数）"
            )
        p, rc, f1 = float(r["测试集Precision"]), float(r["测试集Recall"]), float(r["测试集F1"])
        if not (
            0.0 <= p <= 1.0 and 0.0 <= rc <= 1.0 and 0.0 <= f1 <= 1.0 and 0.0 <= r["PR_AUC平均精度"] <= 1.0
        ):
            problems.append(f"策略 {r['爬坡策略']} 指标越出 [0,1]")
        if p + rc > 0 and not math.isclose(2.0 * p * rc / (p + rc), f1, rel_tol=0.0, abs_tol=1e-12):
            problems.append(f"策略 {r['爬坡策略']} 违反 F1 = 2PR/(P+R) 恒等式")
        elif p + rc == 0 and abs(f1) > 1e-12:
            problems.append(f"策略 {r['爬坡策略']} P+R=0 但 F1 非零")

    if raw.get("crosscheck_p50_fixed_threshold_max_diff_vs_baseline", 1.0) > 1e-12:
        problems.append("P50 固定阈值爬坡指标与基线 ramp_metrics 差异超过 1e-12")
    ag = raw.get("val_alpha_grid_pr_auc", {})
    if ag and not math.isclose(
        float(raw.get("best_ensemble_val_pr_auc", -1)), max(ag.values()), rel_tol=0.0, abs_tol=1e-12
    ):
        problems.append("best_ensemble_val_pr_auc 不等于验证集 α 网格最大值")
    return problems


def export() -> None:
    """实时运行分位数与爬坡深化基准并写出 PNG、docs/quantile_ramp_deepening_results.json 与 README 专属区块。"""
    from pv_forecast.config import FEATURE_MODE_NWP, ModelParams, PhysicsParams
    from pv_forecast.data import load_nwp_forecast, load_public_weather, prepare_forecast_dataset
    from pv_forecast.quantile_ramp_pit import run_quantile_ramp_pit_benchmark

    nwp_df, _ = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    phys, params = PhysicsParams(), ModelParams()
    ds = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)

    res = run_quantile_ramp_pit_benchmark(
        ds,
        phys,
        params,
        feature_mode=FEATURE_MODE_NWP,
        ramp_threshold_pct=0.20,
        train_ratio=0.8,
        max_iter=200,
    )
    det = res["test_detail"]
    raw = {
        "max_iter": res["max_iter"],
        "ramp_threshold_pct": 0.20,
        "ramp_threshold_kw": res["ramp_threshold_kw"],
        "best_ensemble_alpha": res["best_ensemble_alpha"],
        "best_ensemble_val_pr_auc": res["best_ensemble_val_pr_auc"],
        "val_alpha_grid_pr_auc": to_native(res["val_alpha_grid_pr_auc"]),
        "reliability_table": to_native(res["reliability_table"]),
        "calibration_summary": to_native(res["calibration_summary"]),
        "ramp_table": to_native(res["ramp_table"]),
        "crosscheck_p50_fixed_threshold_max_diff_vs_baseline": res[
            "crosscheck_p50_fixed_threshold_max_diff_vs_baseline"
        ],
        "offsets_daylight_cal": to_native(res["offsets_daylight_cal"]),
        "_detail_arrays": {
            "y_true_kw": [float(v) for v in det["y_true_kw"].to_numpy()],
            "p50_raw_kw": [float(v) for v in det["p50_raw_kw"].to_numpy()],
            "direct_prob_ramp": [float(v) for v in det["direct_prob_ramp"].to_numpy()],
        },
    }
    pngs = plot_figures(raw)
    raw_clean = {k: v for k, v in raw.items() if not k.startswith("_")}
    section_md = render_section_md(raw_clean)
    check_strings = [
        f"{raw['calibration_summary']['mean_abs_quantile_coverage_err_raw']:.6f}",
        f"{raw['calibration_summary']['mean_abs_quantile_coverage_err_calibrated']:.6f}",
        f"{raw['calibration_summary']['mean_abs_err_reduction_pct']:.2f}%",
        *(f"{r['PR_AUC平均精度']:.4f}" for r in raw["ramp_table"]),
        *(f"docs/images/{p}" for p in pngs),
    ]
    doc = {
        "quantile_ramp_deepening": {
            "raw": raw_clean,
            "png_files": pngs,
            "check_strings": check_strings,
            "section_md": section_md,
        }
    }
    OUT_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    readme = README_PATH.read_text(encoding="utf-8")
    block = f"{START_MARK}\n{section_md.strip()}\n{END_MARK}"
    pattern = re.escape(START_MARK) + r".*?" + re.escape(END_MARK)
    if re.search(pattern, readme, flags=re.S):
        new_readme = re.sub(pattern, lambda _: block, readme, count=1, flags=re.S)
    else:
        new_readme = readme.rstrip() + "\n\n" + block + "\n"
    README_PATH.write_text(new_readme, encoding="utf-8")

    problems = check_existing()
    if problems:
        for p in problems:
            print("[FAIL]", p)
        raise SystemExit(2)
    print(
        "[OK] 深化模块基准导出并校验通过：07/08 PNG + docs/quantile_ramp_deepening_results.json + README QUANTILE_RAMP 区块。"
    )


def main(argv: list[str] | None = None) -> int:
    """命令行入口：--check 仅做纯标准库离线一致性核验。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="仅离线核验 JSON/README/PNG/混淆矩阵/F1 恒等式（纯标准库）"
    )
    args = parser.parse_args(argv)
    if args.check:
        problems = check_existing()
        if problems:
            for p in problems:
                print("[FAIL]", p)
            return 1
        print(
            "[OK] 深度分析 分位数与爬坡深化 quantile_ramp_deepening_results.json / README / PNG / 混淆矩阵与 F1 恒等式核验全部一致。"
        )
        return 0
    export()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
