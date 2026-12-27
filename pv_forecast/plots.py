"""Static Chinese-labeled matplotlib figures for README PNG export and offline HTML report.

Every public figure builder calls setup_cjk_font() internally so callers (scripts, tests,
Streamlit HTML export) never need to remember font setup. Pure Python (no streamlit import).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from pv_forecast.config import MODEL_ORDER, PALETTE, SEASON_ORDER, WEATHER_ORDER
from pv_forecast.reporting import setup_cjk_font

MODEL_SHORT_LABELS: dict[str, str] = {
    "persistence": "持续法",
    "ridge": "Ridge",
    "random_forest": "随机森林",
    "hgb": "HGB",
}


def select_representative_days(dataset: pd.DataFrame, test_mask: np.ndarray) -> dict[str, str]:
    """Deterministically pick one clear and one overcast test date using ACTUAL (realized) cloud cover.

    Representative days describe realized weather on the day:
    - 晴天代表日：白天实际平均云量 ≤20% 的日期中，白天平均参考目标功率最高的一天。
    - 阴天代表日：白天实际平均云量 ≥70% 的日期中，实际平均云量最高（并列取发电低者）的一天。
    Falls back to global min/max mean actual cloud cover if thresholds produce an empty set.
    """
    cc_col = "obs_cloudcover" if dataset["obs_cloudcover"].notna().any() else "fc_cloudcover"
    sub = dataset.loc[test_mask]
    day_part = sub.loc[~sub["is_night"]]
    grp = day_part.groupby(day_part["timestamp"].dt.strftime("%Y-%m-%d")).agg(
        mean_cloud=(cc_col, "mean"),
        mean_power=("y_true_kw", "mean"),
    )
    clear_pool = grp[grp["mean_cloud"] <= 20.0]
    if clear_pool.empty:
        clear_pool = grp.sort_values(["mean_cloud", "mean_power"], ascending=[True, False]).head(5)
    clear_day = str(clear_pool.sort_values("mean_power", ascending=False).index[0])

    over_pool = grp[grp["mean_cloud"] >= 70.0]
    if over_pool.empty:
        over_day = str(grp.sort_values("mean_cloud", ascending=False).index[0])
    else:
        over_day = str(over_pool.sort_values(["mean_cloud", "mean_power"], ascending=[False, True]).index[0])
    return {"clear_day": clear_day, "overcast_day": over_day}


def _plot_single_day_panel(
    ax, day_df: pd.DataFrame, post_preds_for_day: dict[str, np.ndarray], title: str
) -> None:
    """Plot 24h truth + four model curves on one day panel with shaded night hours."""
    h = day_df["hour_plot"].to_numpy(dtype=float)
    y = day_df["y_true_kw"].to_numpy(dtype=float)
    night = day_df["is_night"].to_numpy(dtype=bool)

    in_block = False
    start = 0
    for i in range(len(night) + 1):
        cur = bool(night[i]) if i < len(night) else False
        if cur and not in_block:
            in_block, start = True, i
        elif not cur and in_block:
            ax.axvspan(h[start] - 0.5, h[i - 1] + 0.5, color=PALETTE["night_bg"], alpha=0.7, zorder=0)
            in_block = False

    ax.plot(h, y, color=PALETTE["truth"], lw=2.8, ls="-", label="目标功率（真值）", zorder=4)
    styles = {
        "persistence": ("--", "o", 1.8, 3),
        "ridge": (":", "s", 1.8, 3),
        "random_forest": ("-.", "^", 1.9, 4),
        "hgb": ("-", None, 2.2, 5),
    }
    for key in MODEL_ORDER:
        ls, marker, lw, zorder = styles[key]
        color = PALETTE["hgb"] if key == "hgb" else PALETTE[key]
        ax.plot(
            h,
            post_preds_for_day[key],
            color=color,
            ls=ls,
            marker=marker,
            ms=3.0,
            lw=lw,
            label=MODEL_SHORT_LABELS[key],
            zorder=zorder,
        )

    ax.set_title(title, fontsize=11, fontweight="bold", pad=8)
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylim(bottom=0.0)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("小时（本地时间 Asia/Shanghai，区间末整点）")
    ax.set_ylabel("交流功率（kW）")
    ax.grid(True, alpha=0.25)


def _subset_day(dataset: pd.DataFrame, date_str: str) -> tuple[pd.DataFrame, np.ndarray]:
    mask = dataset["timestamp"].dt.strftime("%Y-%m-%d") == date_str
    sub = dataset.loc[mask].reset_index(drop=True).copy()
    if len(sub) != 24:
        raise ValueError(f"日期 {date_str} 在数据集中不足 24 小时（实际 {len(sub)} 行）。")
    sub["hour_plot"] = sub["timestamp"].dt.hour.to_numpy(dtype=float)
    return sub, mask.to_numpy()


def fig_typical_days_forecast(
    dataset: pd.DataFrame,
    test_mask: np.ndarray,
    post_preds: dict[str, np.ndarray],
    phys_capacity_kw: float,
    clear_date: str | None = None,
    overcast_date: str | None = None,
) -> Figure:
    """Two-panel 24h forecast curves on a representative clear day and an overcast day (2024 test)."""
    setup_cjk_font()
    picked = select_representative_days(dataset, test_mask)
    d_clear = clear_date or picked["clear_day"]
    d_over = overcast_date or picked["overcast_day"]
    cc_col = "obs_cloudcover" if dataset["obs_cloudcover"].notna().any() else "fc_cloudcover"
    cc_label = "实际云量" if cc_col == "obs_cloudcover" else "预报云量"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11.2, 8.8), sharex=True)
    fig.subplots_adjust(hspace=0.34, top=0.85, bottom=0.09, left=0.08, right=0.98)

    for ax, d_str in ((ax1, d_clear), (ax2, d_over)):
        day_sub, mask_day = _subset_day(dataset, d_str)
        if not (test_mask & mask_day).any():
            d_str = picked["clear_day"] if ax is ax1 else picked["overcast_day"]
            day_sub, mask_day = _subset_day(dataset, d_str)
        day_post = {k: np.asarray(v)[mask_day] for k, v in post_preds.items()}
        day_mask_sub = ~day_sub["is_night"].to_numpy(dtype=bool)
        y_day = day_sub.loc[day_mask_sub, "y_true_kw"].to_numpy(dtype=float)
        mae_by_model = {
            k: float(np.mean(np.abs(day_post[k][day_mask_sub] - y_day))) for k in ("random_forest", "hgb")
        }
        mean_cc_day = float(day_sub.loc[day_mask_sub, cc_col].mean())
        mean_fc_cc = float(day_sub.loc[day_mask_sub, "fc_cloudcover"].mean())
        kind = "晴天代表日" if ax is ax1 else "阴天代表日"
        title = (
            f"{kind} {d_str}（白天{cc_label} {mean_cc_day:.0f}% / 预报云量 {mean_fc_cc:.0f}%，"
            f"白天 MAE：RF {mae_by_model['random_forest']:.2f} kW、HGB {mae_by_model['hgb']:.2f} kW）"
        )
        _plot_single_day_panel(ax, day_sub, day_post, title)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=5, fontsize=9.5, frameon=False
    )
    fig.suptitle(
        f"独立测试集典型日逐时预测曲线（交流额定容量 {phys_capacity_kw:g} kW，灰底为太阳高度角≤0°夜间时段）",
        fontsize=13.0,
        fontweight="bold",
        y=0.975,
    )
    fig.text(
        0.01,
        0.005,
        "输入：提前24h NWP预报云量/温湿度/风速（JMA GSM）+天文几何；目标：ERA5实际气象驱动参考功率（含固定种子云瞬变/降额扰动，非实测SCADA）。",
        fontsize=8.0,
        color="#555555",
    )
    return fig


def fig_metrics_comparison(summary_test: pd.DataFrame) -> Figure:
    """Two-panel comparison: MAE raw vs post-processed, and post-processed RMSE per model."""
    setup_cjk_font()
    labels = [MODEL_SHORT_LABELS[k] for k in summary_test["模型代码"]]
    x = np.arange(len(labels))
    w = 0.36
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.0))
    fig.subplots_adjust(top=0.78, bottom=0.16, wspace=0.24, left=0.07, right=0.98)

    mae_raw = summary_test["MAE原始_kW"].to_numpy(dtype=float)
    mae_post = summary_test["MAE后处理_kW"].to_numpy(dtype=float)
    b1 = ax1.bar(x - w / 2, mae_raw, width=w, color="#90A4AE", label="原始输出 MAE（无后处理）")
    b2 = ax1.bar(x + w / 2, mae_post, width=w, color=PALETTE["hgb"], label="物理后处理后 MAE")
    ax1.bar_label(b1, fmt="%.2f", fontsize=8.5, padding=3)
    ax1.bar_label(b2, fmt="%.2f", fontsize=8.5, padding=3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("平均绝对误差 MAE（kW）")
    ax1.set_ylim(0, max(float(mae_raw.max()), float(mae_post.max())) * 1.22)
    ax1.set_title("物理后处理（夜间置零+非负+上限）对 MAE 的影响", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)

    rmse_post = summary_test["RMSE后处理_kW"].to_numpy(dtype=float)
    colors = [PALETTE["persistence"], PALETTE["ridge"], PALETTE["random_forest"], PALETTE["hgb"]]
    b3 = ax2.bar(x, rmse_post, width=0.55, color=colors, alpha=0.9)
    ax2.bar_label(b3, fmt="%.2f", fontsize=9, padding=3)
    for xi, (_, row) in zip(x, summary_test.iterrows(), strict=False):
        ax2.text(
            xi,
            rmse_post[xi] * 0.5,
            f"R²\n{row['R2后处理']:.3f}",
            ha="center",
            va="center",
            fontsize=8.5,
            color="white",
            fontweight="bold",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("均方根误差 RMSE（kW，物理后处理后）")
    ax2.set_ylim(0, float(rmse_post.max()) * 1.22)
    ax2.set_title("独立测试集 RMSE（柱内标注后处理 R²）", fontsize=11.5, fontweight="bold", pad=10)

    n_hours = int(summary_test["样本小时数"].iloc[0]) if "样本小时数" in summary_test.columns else 8784
    fig.suptitle(
        f"光伏功率预测模型精度对比（独立测试集 {n_hours:,} 小时，日前 NWP 输入）",
        fontsize=13.5,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.01,
        0.012,
        "注：MAE/RMSE 单位 kW；nMAE/nRMSE 以交流额定容量归一化（公式见 README）；线性回归原始 MAE 高于持续法，夜间置零后显著改善。",
        fontsize=8.5,
        color="#555555",
    )
    return fig


def fig_feature_importance(fi_df: pd.DataFrame, top_n: int = 10, perm_repeats: int = 4) -> Figure:
    """Horizontal grouped bar chart of permutation importance (MAE increase, kW) for top features."""
    setup_cjk_font()
    top = fi_df.head(top_n).iloc[::-1].reset_index(drop=True)
    y = np.arange(len(top))
    h = 0.25
    fig, ax = plt.subplots(figsize=(10.8, 7.2))
    fig.subplots_adjust(top=0.86, bottom=0.12, left=0.26, right=0.96)

    b1 = ax.barh(y + h, top["HGB重要度"], height=h, color=PALETTE["hgb"], label="梯度提升（HGB）")
    b2 = ax.barh(y, top["随机森林重要度"], height=h, color=PALETTE["random_forest"], label="随机森林")
    b3 = ax.barh(y - h, top["Ridge重要度"], height=h, color=PALETTE["ridge"], label="线性回归（Ridge）")

    xmax = float(top[["HGB重要度", "随机森林重要度", "Ridge重要度"]].to_numpy().max())
    xmin = float(top[["HGB重要度", "随机森林重要度", "Ridge重要度"]].to_numpy().min())
    min_label_v = max(xmax, 1.0) * 0.04  # omit near-zero labels to avoid overlapping tiny annotations
    for bars in (b1, b2, b3):
        for bar in bars:
            v = bar.get_width()
            if abs(v) < min_label_v:
                continue
            offset = 0.02 * (abs(top["HGB重要度"]).max() + 1e-6)
            x_txt = v + offset if v >= 0 else v - offset
            ha = "left" if v >= 0 else "right"
            ax.text(x_txt, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", ha=ha, fontsize=8.0)

    ax.axvline(0.0, color="#444444", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(top["特征中文名"].tolist(), fontsize=9.5)
    pad = 0.16 * max(xmax, 1e-6)
    ax.set_xlim(min(xmin - pad * 0.5, -0.05 * pad), xmax * 1.18 + 0.05)
    ax.set_xlabel("置换重要性：特征打乱后的 MAE 增加量（kW，越大越重要）")
    ax.set_title(
        f"Top {len(top)} 特征置换重要性（基于原始预测，测试集固定抽样）",
        fontsize=13,
        fontweight="bold",
        pad=34,
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, fontsize=9.5, frameon=False)
    ax.grid(axis="y", visible=False)
    fig.text(
        0.01,
        0.012,
        f"口径：测试集固定随机种子抽样上对每个特征随机打乱 {perm_repeats} 次取均值，度量 MAE（kW）增量；负值表示打乱后误差未上升。",
        fontsize=8.5,
        color="#555555",
    )
    return fig


def fig_error_analysis(
    by_weather: pd.DataFrame, by_season: pd.DataFrame, weather_scope: str | None = None
) -> Figure:
    """Two-panel MAE breakdown: daytime weather type (clear/partly/overcast) and season (all hours)."""
    setup_cjk_font()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 5.0))
    fig.subplots_adjust(top=0.78, bottom=0.18, wspace=0.26, left=0.06, right=0.98)
    colors = [PALETTE["persistence"], PALETTE["ridge"], PALETTE["random_forest"], PALETTE["hgb"]]
    w = 0.2

    for ax, df, group_col, order, title in [
        (ax1, by_weather, "天气类型", WEATHER_ORDER, "白天不同天气类型 MAE（仅非夜间时段）"),
        (ax2, by_season, "季节", SEASON_ORDER, "四季 MAE（全天含夜间小时）"),
    ]:
        x = np.arange(len(order))
        short_xlabels = ["晴天<30%", "多云30~70%", "阴天≥70%"] if group_col == "天气类型" else list(order)
        for mi, key in enumerate(MODEL_ORDER):
            sub = df[df["模型代码"] == key].set_index(group_col).reindex(order)
            vals = sub["MAE_kW"].to_numpy(dtype=float)
            pos = x + (mi - 1.5) * w
            bars = ax.bar(pos, vals, width=w, color=colors[mi], label=MODEL_SHORT_LABELS[key], alpha=0.92)
            ax.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=2, rotation=90)
        ax.set_xticks(x)
        ax.set_xticklabels(short_xlabels, fontsize=9.5)
        ax.set_ylabel("MAE（kW）")
        ymax = float(df["MAE_kW"].max()) if len(df) else 1.0
        ax.set_ylim(0, ymax * 1.28)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)

    ax1.legend(loc="upper left", fontsize=8.5, ncol=2, frameon=True)
    fig.suptitle(
        "预测误差结构拆解（2024 独立测试集，物理后处理后口径）", fontsize=13.5, fontweight="bold", y=0.96
    )
    scope_txt = weather_scope or (
        str(by_weather["统计时段口径"].iloc[0])
        if "统计时段口径" in by_weather.columns and len(by_weather)
        else "天气类型口径见 README"
    )
    fig.text(
        0.01,
        0.015,
        f"{scope_txt}（阈值：云量 <30% 晴天、30%–70% 多云、≥70% 阴天）；季节按气象月份划分（春3–5、夏6–8、秋9–11、冬12–2月）。",
        fontsize=8.5,
        color="#555555",
    )
    return fig
