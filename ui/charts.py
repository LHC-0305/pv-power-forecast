"""Pure Plotly figure builders for the interactive dashboard (no Streamlit dependency)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pv_forecast.config import MODEL_ORDER, PALETTE, SEASON_ORDER, WEATHER_ORDER

MODEL_SHORT: dict[str, str] = {
    "persistence": "持续法",
    "ridge": "线性回归 Ridge",
    "random_forest": "随机森林",
    "hgb": "梯度提升 HGB",
}


def plot_forecast_window(
    timestamps: pd.Series | pd.DatetimeIndex,
    y_true: np.ndarray,
    pred_post: dict[str, np.ndarray],
    night_mask: np.ndarray | None = None,
    title: str = "逐时功率预测曲线（物理后处理后）",
    y_label: str = "交流功率（kW）",
) -> go.Figure:
    """Interactive line chart for a time slice of ground truth and 4 models."""
    ts = pd.DatetimeIndex(timestamps)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=ts,
            y=y_true,
            mode="lines",
            name="目标功率（真值）",
            line=dict(color=PALETTE["truth"], width=3.0),
        )
    )
    styles = {
        "persistence": dict(color=PALETTE["persistence"], width=1.6, dash="dash"),
        "ridge": dict(color=PALETTE["ridge"], width=1.8, dash="dot"),
        "random_forest": dict(color=PALETTE["random_forest"], width=2.2, dash="dashdot"),
        "hgb": dict(color=PALETTE["hgb"], width=2.2),
    }
    for key in MODEL_ORDER:
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=pred_post[key],
                mode="lines",
                name=MODEL_SHORT[key],
                line=styles[key],
                opacity=0.92,
            )
        )
    if night_mask is not None:
        nm = np.asarray(night_mask, dtype=bool)
        # Shade contiguous night blocks.
        start = None
        for i in range(len(nm) + 1):
            cur = bool(nm[i]) if i < len(nm) else False
            if cur and start is None:
                start = i
            elif not cur and start is not None:
                x0 = ts[start].to_pydatetime()
                x1 = ts[i - 1].to_pydatetime() + pd.Timedelta(hours=1)
                fig.add_vrect(
                    x0=x0.to_pydatetime() if hasattr(x0, "to_pydatetime") else x0,
                    x1=x1.to_pydatetime() if hasattr(x1, "to_pydatetime") else x1,
                    fillcolor="#ECEFF1",
                    opacity=0.55,
                    line_width=0,
                    layer="below",
                )
                start = None
    fig.update_layout(
        title=title,
        height=480,
        hovermode="x unified",
        xaxis_title="时间",
        yaxis_title=y_label,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=30, t=90, b=50),
    )
    fig.update_yaxes(rangemode="tozero")
    return fig


def plot_metrics_bars(summary_test: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing raw MAE, post-processed MAE and post-processed RMSE."""
    labels = [MODEL_SHORT[k] for k in summary_test["模型代码"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=summary_test["MAE原始_kW"],
            name="MAE 原始输出（kW）",
            marker_color="#B0BEC5",
            text=[f"{v:.2f}" for v in summary_test["MAE原始_kW"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=summary_test["MAE后处理_kW"],
            name="MAE 物理后处理（kW）",
            marker_color=PALETTE["hgb"],
            text=[f"{v:.2f}" for v in summary_test["MAE后处理_kW"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=summary_test["RMSE后处理_kW"],
            name="RMSE 物理后处理（kW）",
            marker_color="#FB8C00",
            text=[f"{v:.2f}" for v in summary_test["RMSE后处理_kW"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        barmode="group",
        height=460,
        title="模型误差对比（原始 vs 物理后处理）",
        yaxis_title="误差（kW，越小越好）",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=60, r=30, t=90, b=50),
    )
    return fig


def plot_feature_importance(fi_df: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Horizontal grouped bar chart of permutation importance (MAE increase in kW)."""
    top = fi_df.head(top_n).iloc[::-1].reset_index(drop=True)
    fig = go.Figure()
    for col, label, color in [
        ("Ridge重要度", "线性回归 Ridge", PALETTE["ridge"]),
        ("随机森林重要度", "随机森林", PALETTE["random_forest"]),
        ("HGB重要度", "梯度提升 HGB", PALETTE["hgb"]),
    ]:
        fig.add_trace(
            go.Bar(y=top["特征中文名"], x=top[col], name=label, orientation="h", marker_color=color)
        )
    fig.update_layout(
        barmode="group",
        height=520,
        title=f"Top {len(top)} 特征置换重要性（MAE 增量 kW）",
        xaxis_title="打乱特征后 MAE 增加量（kW，越大越重要）",
        yaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=210, r=30, t=90, b=50),
    )
    return fig


def plot_error_breakdown(by_weather: pd.DataFrame, by_season: pd.DataFrame) -> go.Figure:
    """Two-panel MAE breakdown: daytime forecast-weather groups and meteorological seasons."""
    fig = make_subplots(
        cols=2, rows=1, subplot_titles=("白天不同天气类型 MAE（按预报云量分组）", "四季 MAE（含夜间小时）")
    )
    colors = [PALETTE[k] for k in MODEL_ORDER]
    for mi, key in enumerate(MODEL_ORDER):
        wsub = by_weather[by_weather["模型代码"] == key].set_index("天气类型").reindex(WEATHER_ORDER)
        ssub = by_season[by_season["模型代码"] == key].set_index("季节").reindex(SEASON_ORDER)
        fig.add_trace(
            go.Bar(
                x=["晴天<30%", "多云30~70%", "阴天≥70%"],
                y=wsub["MAE_kW"].to_numpy(),
                name=MODEL_SHORT[key],
                legendgroup=key,
                marker_color=colors[mi],
                showlegend=True,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=list(SEASON_ORDER),
                y=ssub["MAE_kW"].to_numpy(),
                name=MODEL_SHORT[key],
                legendgroup=key,
                marker_color=colors[mi],
                showlegend=False,
            ),
            row=1,
            col=2,
        )
    fig.update_layout(
        barmode="group",
        height=460,
        legend=dict(orientation="h", yanchor="bottom", y=1.10, x=0),
        margin=dict(l=60, r=30, t=110, b=50),
    )
    fig.update_yaxes(title_text="MAE（kW）", row=1, col=1)
    fig.update_yaxes(title_text="MAE（kW）", row=1, col=2)
    return fig


def plot_actual_vs_predicted(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "随机森林",
    capacity_kw: float = 100.0,
) -> go.Figure:
    """Scatter plot of predicted vs true power against 45° identity line (post-processed)."""
    t = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    lim = float(max(capacity_kw, np.nanmax(t) if len(t) else 1.0, np.nanmax(p) if len(p) else 1.0)) * 1.05
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=t,
            y=p,
            mode="markers",
            name="测试集小时样本",
            marker=dict(size=5, color=PALETTE["hgb"], opacity=0.35),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, lim],
            y=[0, lim],
            mode="lines",
            name="理想 45° 对角线",
            line=dict(color=PALETTE["truth"], dash="dash", width=2),
        )
    )
    fig.update_layout(
        title=f"{model_name}：预测值 vs 目标功率（物理后处理后）",
        xaxis_title="目标功率（kW）",
        yaxis_title="预测功率（kW）",
        height=430,
        showlegend=False,
        margin=dict(l=60, r=30, t=60, b=50),
    )
    return fig
