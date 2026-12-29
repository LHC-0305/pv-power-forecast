"""Streamlit dashboard for PV power forecasting platform (presentation layer only).

All physics, feature engineering, training and metrics live in ``pv_forecast/*`` and are unit-tested
independently. Interactive UI charts use Plotly; exported offline HTML reports use matplotlib
figures with self-contained CJK font setup and PNG embedding.
"""

from __future__ import annotations

import io
from datetime import date
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pv_forecast.config import (
    FEATURE_MODE_LABELS,
    FEATURE_MODE_POSTHOC,
    MODEL_LABELS,
    MODEL_ORDER,
    ModelParams,
    PhysicsParams,
    feature_columns_for_mode,
)
from pv_forecast.data import (
    build_upload_template_df,
    load_nwp_forecast,
    load_public_weather,
    normalize_uploaded_weather,
    prepare_forecast_dataset,
    split_summary,
    split_time_series,
    split_uploaded_chronological,
)
from pv_forecast.models import build_postprocessed_all, predict_ml_models, regression_metrics, run_benchmark
from pv_forecast.plots import (
    fig_error_analysis,
    fig_feature_importance,
    fig_metrics_comparison,
    fig_typical_days_forecast,
)
from pv_forecast.probabilistic import run_probabilistic_benchmark
from pv_forecast.reporting import html_report_bytes, to_csv_bytes, to_excel_bytes
from ui import charts

APP_TITLE = "光伏功率预测平台（日前 NWP 驱动）"


@st.cache_resource(show_spinner=False)
def _load_public_inputs_cached() -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    """Load and SHA-256 verify bundled JMA NWP and ERA5 snapshots once per server process."""
    nwp_df, nwp_meta = load_nwp_forecast(verify_hash=True)
    era5_df, era5_meta = load_public_weather(verify_hash=True)
    return nwp_df, nwp_meta, era5_df, era5_meta


@st.cache_resource(show_spinner=False)
def _run_public_benchmark_cached(
    phys: PhysicsParams,
    params: ModelParams,
    train_ratio: float,
    feature_mode: str,
) -> dict[str, Any]:
    """Train & evaluate on public dual-source benchmark (cached by immutable parameter objects)."""
    nwp_df, _, era5_df, _ = _load_public_inputs_cached()
    ds = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)
    masks = split_time_series(ds, train_ratio=train_ratio)
    res = run_benchmark(
        ds, phys, params, train_ratio=train_ratio, feature_mode=feature_mode, masks_override=masks
    )
    return {"kind": "public", "dataset": ds, "result": res, "masks": masks, "phys": phys, "params": params}


@st.cache_resource(show_spinner=False)
def _run_upload_retrain_cached(
    upload_bytes: bytes,
    power_col: str | None,
    phys: PhysicsParams,
    params: ModelParams,
    train_ratio: float,
    feature_mode: str,
) -> dict[str, Any]:
    """Clean uploaded CSV and retrain all 4 models on chronological train/val/test split."""
    raw = pd.read_csv(io.BytesIO(upload_bytes))
    clean, up_info = normalize_uploaded_weather(raw, power_col_override=power_col)
    ext_power = clean["power_kw"].to_numpy(dtype=float) if up_info["has_power_kw"] else None
    obs_for_ref = clean if up_info["has_full_irradiance"] else None
    ds = prepare_forecast_dataset(clean, phys, obs_weather=obs_for_ref, power_kw=ext_power)
    masks = split_uploaded_chronological(ds, train_ratio=train_ratio)
    res = run_benchmark(
        ds, phys, params, train_ratio=train_ratio, feature_mode=feature_mode, masks_override=masks
    )
    return {
        "kind": "upload_retrain",
        "dataset": ds,
        "result": res,
        "masks": masks,
        "phys": phys,
        "params": params,
        "upload_info": up_info,
    }


def _predict_on_upload_with_pretrained(
    clean: pd.DataFrame,
    up_info: dict,
    phys: PhysicsParams,
    feature_mode: str,
    base: dict[str, Any],
) -> dict[str, Any]:
    """Predict uploaded window using ONLY models trained on public pre-2024 training period.

    Never refits on uploaded labels -> genuine out-of-sample inference on new periods.
    """
    ext_power = clean["power_kw"].to_numpy(dtype=float) if up_info["has_power_kw"] else None
    ds = prepare_forecast_dataset(clean, phys, obs_weather=None, power_kw=ext_power)
    cols = feature_columns_for_mode(feature_mode)
    fitted = base["result"]["models"]
    X = ds[cols]
    raw_ml = predict_ml_models(fitted, X, cols)
    raw_all = {"persistence": ds["power_lag_24"].to_numpy(dtype=float), **raw_ml}
    post_all = build_postprocessed_all(raw_all, ds["is_night"].to_numpy(dtype=bool), phys.ac_capacity_kw)

    has_y = bool(up_info["has_power_kw"]) and bool(np.isfinite(ds["y_true_kw"]).any())
    summary_rows = []
    if has_y:
        y_eval = ds["y_true_kw"].to_numpy(dtype=float)
        base_mae = regression_metrics(y_eval, post_all["persistence"], phys.ac_capacity_kw)["mae_kw"]
        for key in MODEL_ORDER:
            mr = regression_metrics(y_eval, raw_all[key], phys.ac_capacity_kw)
            mp = regression_metrics(y_eval, post_all[key], phys.ac_capacity_kw)
            summary_rows.append(
                {
                    "模型": MODEL_LABELS[key],
                    "模型代码": key,
                    "MAE原始_kW": mr["mae_kw"],
                    "MAE后处理_kW": mp["mae_kw"],
                    "RMSE后处理_kW": mp["rmse_kw"],
                    "R2后处理": mp["r2"],
                    "nRMSE后处理_pct": mp["nrmse_pct"],
                    "MAE下降_pct": (mr["mae_kw"] - mp["mae_kw"]) / mr["mae_kw"] * 100.0
                    if mr["mae_kw"] > 0
                    else 0.0,
                    "MAE技巧评分_vs持续法_pct": (1.0 - mp["mae_kw"] / base_mae) * 100.0
                    if base_mae > 0
                    else 0.0,
                    "样本小时数": int(mp["n_samples"]),
                }
            )
    return {
        "kind": "upload_predict",
        "dataset": ds,
        "pred_raw": raw_all,
        "pred_post": post_all,
        "summary": pd.DataFrame(summary_rows),
        "has_y": has_y,
        "upload_info": up_info,
        "phys": phys,
        "feature_mode": feature_mode,
    }


@st.cache_data(show_spinner=False)
def _template_csv_cached() -> bytes:
    nwp_df, _, era5_df, _ = _load_public_inputs_cached()
    tdf = build_upload_template_df(nwp_df, era5_df, PhysicsParams(), start_date="2024-06-01", hours=720)
    return to_csv_bytes(tdf)


def _prediction_detail_frame(
    ds: pd.DataFrame,
    mask: np.ndarray,
    pred_post: dict[str, np.ndarray],
    pred_raw: dict[str, np.ndarray],
) -> pd.DataFrame:
    sub = ds.loc[mask, ["timestamp", "y_true_kw", "is_night", "fc_cloudcover"]].reset_index(drop=True)
    out = pd.DataFrame(
        {
            "时间": sub["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "是否夜间": sub["is_night"].map({True: "是", False: "否"}),
            "预报云量_pct": sub["fc_cloudcover"],
            "目标功率_kW": np.round(sub["y_true_kw"].to_numpy(dtype=float), 4),
        }
    )
    for key in MODEL_ORDER:
        short = MODEL_LABELS[key]
        out[f"{short}_原始_kW"] = np.round(np.asarray(pred_raw[key])[mask], 4)
        out[f"{short}_后处理_kW"] = np.round(np.asarray(pred_post[key])[mask], 4)
    return out


def _build_full_report_html(
    ds: pd.DataFrame,
    test_mask: np.ndarray,
    result: dict,
    phys: PhysicsParams,
    params: ModelParams,
    subtitle: str,
    source_note: str,
) -> bytes:
    """Build offline HTML report with 4 CJK matplotlib PNGs and guaranteed figure cleanup."""
    figs = [
        (
            "图1 典型晴天与阴天 24h 预测曲线",
            fig_typical_days_forecast(ds, test_mask, result["pred_post"], phys.ac_capacity_kw),
        ),
        ("图2 模型精度与物理后处理对比", fig_metrics_comparison(result["summary_test"])),
        (
            "图3 特征置换重要性（Top 10）",
            fig_feature_importance(result["feature_importance"], top_n=10, perm_repeats=params.perm_repeats),
        ),
        ("图4 天气与季节误差结构拆解", fig_error_analysis(result["by_weather"], result["by_season"])),
    ]
    try:
        s = result["summary_test"].set_index("模型代码")
        best_key = str(s["MAE后处理_kW"].idxmin())
        kpis = [
            ("最优模型（测试集）", MODEL_LABELS[best_key]),
            ("最优 MAE（后处理）", f"{s.loc[best_key, 'MAE后处理_kW']:.2f} kW"),
            ("最优 R²（后处理）", f"{s.loc[best_key, 'R2后处理']:.4f}"),
            ("最优 MAE 较持续法降幅", f"{s.loc[best_key, 'MAE技巧评分_vs持续法_pct']:.2f}%"),
        ]
        notes = [
            source_note,
            f"目标功率口径：{result['target_provenance']}。非实测 SCADA 数据时，功率由公开物理模型加固定种子扰动生成，公式与种子全部公开。",
            "物理后处理公式：夜间（真太阳高度角 ≤ 0°，纯天文几何已知）强制 P=0；白天非负截断 max(0, P_raw)；上限截断 min(P_ac_max, P_raw)。",
            "nMAE(%) = MAE / P_ac_rated × 100；nRMSE(%) = RMSE / P_ac_rated × 100；MAE 技巧评分 = (1 - MAE_model / MAE_persistence) × 100%。",
            "时间序列防泄漏：StandardScaler 仅在训练集拟合；训练、验证、测试严格按时间先后排列互不重叠；模式 A 特征不含当期实测辐照。",
            f"关键参数：容量 {phys.capacity_kwp} kWp，倾角 {phys.tilt_deg}°，NOCT {phys.noct_c}°C，系统损失率 {phys.sys_loss_frac:.2%}，"
            f"随机种子 {params.random_seed}，扰动开关 {phys.enable_operational_perturbation}。",
            "引用：Weather data by Open-Meteo.com（JMA GSM Previous Runs 提前24h预报 + ERA5 再分析，CC BY 4.0，非商业免费条款）。",
        ]
        tables = [
            ("核心模型指标汇总（测试集）", result["summary_test"].round(4)),
            ("特征重要性", result["feature_importance"].round(4)),
            ("天气类型误差（预报云量分组，白天）", result["by_weather"].round(4)),
            ("季节误差（含夜间）", result["by_season"].round(4)),
        ]
        return html_report_bytes(APP_TITLE, subtitle, kpis, figs, tables, notes)
    finally:
        for _, f in figs:
            plt.close(f)


def _render_sidebar() -> dict[str, Any]:
    st.sidebar.header("参数与数据源设置")
    data_source = st.sidebar.radio(
        "数据来源", ["内置公开双源基准（推荐）", "上传 CSV 数据"], key="data_source"
    )

    feature_mode_label = st.sidebar.selectbox(
        "预测任务口径（特征边界）",
        options=list(FEATURE_MODE_LABELS.values()),
        index=0,
        key="feature_mode_label",
    )
    feature_mode = next(k for k, v in FEATURE_MODE_LABELS.items() if v == feature_mode_label)
    if feature_mode == FEATURE_MODE_POSTHOC:
        st.sidebar.warning(
            "当前为教学对照模式：输入含当期实际辐照，R² 会虚高至约 0.99，请勿当作日前预测精度解读。"
        )

    with st.sidebar.expander("模型超参数（可调后自动重训）", expanded=False):
        ridge_alpha = st.number_input(
            "Ridge 正则化 alpha", min_value=0.0, max_value=100.0, value=1.0, step=0.1
        )
        rf_n = st.slider("随机森林树数量", 20, 300, 100, step=10)
        rf_depth = st.slider("随机森林最大深度", 4, 30, 16, step=1)
        hgb_iter = st.slider("HGB 迭代次数（树数量）", 50, 500, 200, step=25)
        hgb_lr = st.slider("HGB 学习率", 0.01, 0.3, 0.06, step=0.01)
        seed = st.number_input("随机种子 random_state", min_value=0, max_value=999999, value=42, step=1)
        train_ratio = st.slider("训练集占历史/前段比例", 0.6, 0.9, 0.8, step=0.05)

    with st.sidebar.expander("站址与物理参考模型（影响目标/几何）", expanded=False):
        lat = st.number_input(
            "纬度（°N）", min_value=-60.0, max_value=75.0, value=39.9, step=0.1, format="%.2f"
        )
        lon = st.number_input(
            "经度（°E）", min_value=70.0, max_value=145.0, value=116.4, step=0.1, format="%.2f"
        )
        cap = st.number_input("直流装机容量（kWp）", min_value=10.0, max_value=1000.0, value=100.0, step=10.0)
        inv_ratio = st.slider("逆变器交流容配比（交流上限=容量×比值）", 0.5, 1.5, 1.0, step=0.05)
        tilt = st.slider("固定倾角 β（°，正南朝向）", 0.0, 90.0, 40.0, step=5.0)
        noct = st.slider("NOCT 标称工作温度（°C）", 30.0, 55.0, 45.0, step=1.0)
        loss_pct = st.slider("系统综合损失率（含逆变器/线损/灰尘，%）", 0.0, 35.0, 14.0, step=1.0)
        cutoff = st.slider("夜间辐照截止阈值（W/m²）", 0.0, 20.0, 5.0, step=1.0)
        perturb = st.checkbox("启用云瞬变与随机降额扰动（贴近真实出力波动）", value=True)
        sigma = st.slider("碎云瞬变波动强度 sigma", 0.0, 0.30, 0.12, step=0.01, disabled=not perturb)

    phys = PhysicsParams(
        capacity_kwp=float(cap),
        latitude=float(lat),
        longitude=float(lon),
        tilt_deg=float(tilt),
        noct_c=float(noct),
        sys_loss_frac=float(loss_pct) / 100.0,
        inverter_ac_ratio=float(inv_ratio),
        night_irradiance_cutoff_wm2=float(cutoff),
        enable_operational_perturbation=bool(perturb),
        cloud_transient_base_sigma=float(sigma),
    )
    params = ModelParams(
        random_seed=int(seed),
        ridge_alpha=float(ridge_alpha),
        rf_n_estimators=int(rf_n),
        rf_max_depth=int(rf_depth),
        hgb_max_iter=int(hgb_iter),
        hgb_learning_rate=float(hgb_lr),
    )

    cfg: dict[str, Any] = {
        "data_source": data_source,
        "feature_mode": feature_mode,
        "phys": phys,
        "params": params,
        "train_ratio": float(train_ratio),
        "power_col": None,
        "upload_mode": None,
        "uploaded_bytes": None,
    }

    if data_source == "上传 CSV 数据":
        cfg["upload_mode"] = st.sidebar.radio(
            "上传数据处理方式",
            ["direct_predict", "retrain"],
            format_func=lambda x: {
                "direct_predict": "直接预测：用内置基准预训练模型推理（不在上传数据上拟合）",
                "retrain": "切分重训：在上传数据按时间前后切分并重新训练评估（≥360h）",
            }[x],
            key="upload_mode_radio",
        )
        uploaded = st.sidebar.file_uploader("上传 CSV 文件（UTF-8 编码）", type=["csv"], key="upload_csv")
        cfg["uploaded_bytes"] = uploaded.getvalue() if uploaded is not None else None
        if uploaded is not None:
            try:
                head_df = pd.read_csv(io.BytesIO(cfg["uploaded_bytes"]))
                opts = ["（自动识别）"] + [str(c) for c in head_df.columns]
                sel = st.sidebar.selectbox(
                    "功率真值列（可选，留空自动识别）", options=opts, key="power_col_sel"
                )
                cfg["power_col"] = None if sel == "（自动识别）" else sel
            except Exception as exc:  # pragma: no cover - defensive preview guard
                st.sidebar.warning(f"CSV 预览失败：{exc}")
    return cfg


def _render_overview_and_overall_metrics(bundle: dict[str, Any]) -> None:
    res = bundle["result"]
    ds = bundle["dataset"]
    masks = res["masks"]
    phys: PhysicsParams = bundle["phys"]
    s_test = res["summary_test"]

    best_row = s_test.loc[s_test["MAE后处理_kW"].idxmin()]
    best_key = str(best_row["模型代码"])
    pers_row = s_test[s_test["模型代码"] == "persistence"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "测试集最优模型 MAE",
        f"{best_row['MAE后处理_kW']:.2f} kW",
        MODEL_LABELS.get(best_key, best_key),
        delta_color="off",
    )
    c2.metric(
        "测试集最优 RMSE",
        f"{best_row['RMSE后处理_kW']:.2f} kW",
        f"R² = {best_row['R2后处理']:.4f}",
        delta_color="off",
    )
    c3.metric(
        "MAE 技巧评分 vs 持续法",
        f"{best_row['MAE技巧评分_vs持续法_pct']:+.2f}%",
        f"持续法 MAE = {pers_row['MAE后处理_kW']:.2f} kW",
        delta_color="off",
    )
    c4.metric(
        "测试集样本数 / 交流容量",
        f"{int(best_row['样本小时数']):,} h",
        f"交流容量 {phys.ac_capacity_kw:.1f} kW",
        delta_color="off",
    )

    st.caption(
        f"当前口径：{FEATURE_MODE_LABELS[res['feature_mode']]} ｜ 目标口径：{res['target_provenance']}。"
        "nMAE/nRMSE 均以交流额定容量为分母归一化（详见 README 公式）。"
    )
    show_s = s_test.drop(columns=["模型代码"]).copy()
    for col in ("MAE原始_kW", "MAE后处理_kW", "RMSE后处理_kW"):
        show_s[col] = show_s[col].round(3)
    show_s["R2后处理"] = show_s["R2后处理"].round(4)
    for col in ("nRMSE后处理_pct", "MAE下降_pct", "MAE技巧评分_vs持续法_pct"):
        show_s[col] = show_s[col].round(2)
    st.dataframe(show_s, width="stretch", hide_index=True)

    st.divider()
    st.subheader("典型日与任意日期预测回放")
    test_ds = ds.loc[masks["test"]].reset_index(drop=True)
    min_d: date = test_ds["timestamp"].min().date()
    max_d: date = test_ds["timestamp"].max().date()
    default_d = pd.Timestamp("2024-06-21").date()
    if not (min_d <= default_d <= max_d):
        default_d = min_d
    chosen_d = st.date_input(
        "选择测试集内任一日期查看 24 小时曲线",
        value=default_d,
        min_value=min_d,
        max_value=max_d,
        key="day_picker",
    )
    day_str = pd.Timestamp(chosen_d).strftime("%Y-%m-%d")
    day_mask_local = (test_ds["timestamp"].dt.strftime("%Y-%m-%d") == day_str).to_numpy()
    if day_mask_local.sum() == 24:
        idx = np.where(day_mask_local)[0]
        ts_win = test_ds.loc[day_mask_local, "timestamp"]
        y_win = test_ds.loc[day_mask_local, "y_true_kw"].to_numpy(dtype=float)
        night_win = test_ds.loc[day_mask_local, "is_night"].to_numpy(dtype=bool)
    else:
        idx = np.arange(min(24, len(test_ds)))
        ts_win = test_ds["timestamp"].iloc[idx]
        y_win = test_ds["y_true_kw"].to_numpy(dtype=float)[idx]
        night_win = test_ds["is_night"].to_numpy(dtype=bool)[idx]
    post_win = {k: np.asarray(v)[masks["test"]][idx] for k, v in res["pred_post"].items()}
    st.plotly_chart(
        charts.plot_forecast_window(
            ts_win, y_win, post_win, night_win, title=f"{day_str} 逐时预测曲线（物理后处理后）"
        ),
        width="stretch",
    )
    st.caption(
        f"测试集时间范围：{min_d} 至 {max_d}；持续法使用昨日同刻（t−24h）功率作为预测值，严格使用过去信息。"
    )

    with st.expander("数据集切分规模与公开数据溯源信息", expanded=False):
        st.dataframe(split_summary(ds, masks), width="stretch", hide_index=True)
        st.markdown(
            "- **NWP 预报快照**：`open_meteo_jma_gsm_day1_beijing_2022_2024.csv`（26,304 行，0 缺失，SHA-256 已校验）\n"
            "- **提前量口径**：`_previous_day1` 按 Open-Meteo 官方定义是有效时间前 24 小时作出的预报值。\n"
            "- **为何 NWP 辐射变量未纳入**：实测 Previous Runs 中 GFS 辐射仅 2024-01-19 后有值、JMA 辐射子变量全空；"
            "本平台只用三年完整覆盖的云量/气温/湿度/风速 4 个 NWP 预报字段，绝不用插值编造辐射预报。"
        )


def _tab_metrics_content(bundle: dict[str, Any]) -> None:
    res = bundle["result"]
    st.subheader("原始输出 vs 物理后处理指标对比")
    st.plotly_chart(charts.plot_metrics_bars(res["summary_test"]), width="stretch")
    st.info(
        "**为什么线性回归原始 MAE 可能比持续法差？** 线性模型把云量—功率非线性关系强行拉成直线，"
        "夜间外推出负功率、中午阴晴交替时结构偏差大；加上“夜间（太阳高度角≤0°）强制置零 + 非负截断 + 交流容量上限截断”后"
        "误差显著收敛。随机森林与 HGB 用非线性分裂拟合几何包络与云量衰减，因此整体精度最高。"
    )
    st.dataframe(res["metrics_long"].round(4), width="stretch", hide_index=True)
    st.download_button(
        "下载完整指标长表 CSV（训练/验证/测试 × 原始/后处理）",
        data=to_csv_bytes(res["metrics_long"].round(6)),
        file_name="pv_forecast_metrics_long.csv",
        mime="text/csv",
        width="stretch",
    )


def _tab_fi_content(bundle: dict[str, Any]) -> None:
    res = bundle["result"]
    params: ModelParams = bundle["params"]
    st.subheader("模型可解释性：置换重要性（Permutation Importance）")
    st.plotly_chart(charts.plot_feature_importance(res["feature_importance"]), width="stretch")
    st.caption(
        f"口径：在测试集固定种子抽取至多 {params.perm_sample_size} 个小时样本，对单个特征打乱 {params.perm_repeats} 次，"
        "记录模型原始预测 MAE 的平均增量（单位 kW）。正值越大代表模型越依赖该特征。"
    )
    st.dataframe(res["feature_importance"].round(4), width="stretch", hide_index=True)


def _tab_error_content(bundle: dict[str, Any]) -> None:
    res = bundle["result"]
    phys: PhysicsParams = bundle["phys"]
    test_mask = res["masks"]["test"]
    st.subheader("不同天气与季节的误差结构")
    st.plotly_chart(charts.plot_error_breakdown(res["by_weather"], res["by_season"]), width="stretch")
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("**白天按预报云量分组（预测前已知，业务预案口径）**")
        st.dataframe(
            res["by_weather"][["天气类型", "模型", "样本小时数", "MAE_kW", "RMSE_kW"]].round(3),
            width="stretch",
            hide_index=True,
        )
    with c_right:
        st.markdown("**白天按实际云量分组（事后复盘，诊断 NWP 云量漏报）**")
        st.dataframe(
            res["by_weather_obs"][["天气类型", "模型", "样本小时数", "MAE_kW", "RMSE_kW"]].round(3),
            width="stretch",
            hide_index=True,
        )
    st.markdown("**模型预测 vs 目标功率散点**")
    chosen_model_label = st.selectbox(
        "选择要查看散点的模型", [MODEL_LABELS[k] for k in MODEL_ORDER], index=3, key="scatter_model_sel"
    )
    sel_key = next(k for k, v in MODEL_LABELS.items() if v == chosen_model_label)
    st.plotly_chart(
        charts.plot_actual_vs_predicted(
            res["test_y_true"],
            np.asarray(res["pred_post"][sel_key])[test_mask],
            chosen_model_label,
            phys.ac_capacity_kw,
        ),
        width="stretch",
    )


@st.cache_data(show_spinner=False)
def _cached_test_exports(
    detail_csv: bytes,
    summary_df: pd.DataFrame,
    long_df: pd.DataFrame,
    season_df: pd.DataFrame,
    weather_fc_df: pd.DataFrame,
    weather_obs_df: pd.DataFrame,
    fi_df: pd.DataFrame,
    meta_df: pd.DataFrame,
) -> tuple[bytes, bytes]:
    """Cached assembly of prediction detail CSV and multi-sheet Excel workbook."""
    # Read back round-trip into detail DataFrame (rows match 1:1).
    detail = pd.read_csv(io.BytesIO(detail_csv))
    sheets = {
        "测试集指标汇总": summary_df.round(6),
        "全口径指标长表": long_df.round(6),
        "季节误差": season_df.round(6),
        "天气误差_预报云量": weather_fc_df.round(6),
        "天气误差_实际云量": weather_obs_df.round(6),
        "特征重要性": fi_df.round(6),
        "测试集预测明细": detail,
        "参数与数据来源": meta_df,
    }
    return detail_csv, to_excel_bytes(sheets)


@st.cache_data(show_spinner=False)
def _cached_html_report(
    _ds: pd.DataFrame,
    _test_mask: np.ndarray,
    _result: dict,
    phys: PhysicsParams,
    params: ModelParams,
    cache_fingerprint: str,
    subtitle: str,
    source_note: str,
) -> bytes:
    del cache_fingerprint  # used purely as explicit cache key component
    return _build_full_report_html(_ds, _test_mask, _result, phys, params, subtitle, source_note)


def _tab_export_content(bundle: dict[str, Any]) -> None:
    res = bundle["result"]
    ds = bundle["dataset"]
    masks = res["masks"]
    test_mask = masks["test"]
    phys: PhysicsParams = bundle["phys"]
    params: ModelParams = bundle["params"]
    st.subheader("导出预测明细、Excel 与离线 HTML 报告")
    st.caption("所有导出文件均在内存生成后直接下载，不在服务器本地留存你的数据。")

    st.download_button(
        "下载上传示例 CSV 模板（2024-06 整月 720h，可回传平台直接复现）",
        data=_template_csv_cached(),
        file_name="pv_forecast_example_template_202406.csv",
        mime="text/csv",
        width="stretch",
    )
    st.download_button(
        "下载指标长表 CSV（48 行，轻量即时下载）",
        data=to_csv_bytes(res["metrics_long"].round(6)),
        file_name="pv_forecast_metrics_long.csv",
        mime="text/csv",
        width="stretch",
    )

    want_full = st.checkbox(
        "生成完整导出文件（8,784h 预测明细 CSV + 8 工作表 Excel + 内嵌高清中文图 HTML 报告）",
        value=False,
        key="gen_full_exports",
        help="首次勾选需生成多表 Excel 与静态报告图，约数秒；生成后缓存，切换标签页或日期不会重复计算。",
    )
    if not want_full:
        st.info(
            "勾选上方选项即可生成完整预测明细 CSV、Excel 工作簿与 HTML 图文报告（默认不预生成以保证界面流畅）。"
        )
        return

    detail = _prediction_detail_frame(ds, test_mask, res["pred_post"], res["pred_raw"])
    meta_rows = [
        ("平台名称", APP_TITLE),
        ("任务口径", FEATURE_MODE_LABELS[res["feature_mode"]]),
        ("特征列", ", ".join(res["feature_columns"])),
        (
            "输入气象来源",
            "Open-Meteo Previous Runs API：JMA GSM 提前24h预报（_previous_day1：气温、湿度、风速、云量），CC BY 4.0",
        ),
        (
            "目标功率驱动气象来源",
            "Open-Meteo Archive API：ERA5 再分析逐时气象（GHI/DNI/DHI/温度/云量），CC BY 4.0",
        ),
        ("目标功率性质", res["target_provenance"]),
        ("夜间定义", "真太阳高度角 ≤ 0°（纯天文几何，提前可知）"),
        (
            "切分口径",
            f"训练 {int(masks['train'].sum())}h / 验证 {int(masks['val'].sum())}h / 测试 {int(masks['test'].sum())}h",
        ),
        ("署名要求", "Weather data by Open-Meteo.com"),
    ]
    meta_df = pd.DataFrame(meta_rows, columns=["项目", "说明"])
    detail_csv_raw = to_csv_bytes(detail)
    _, excel_bytes = _cached_test_exports(
        detail_csv_raw,
        res["summary_test"],
        res["metrics_long"],
        res["by_season"],
        res["by_weather"],
        res["by_weather_obs"],
        res["feature_importance"],
        meta_df,
    )
    c_a, c_b = st.columns(2)
    c_a.download_button(
        "下载测试集预测明细 CSV（UTF-8 BOM）",
        data=detail_csv_raw,
        file_name="pv_forecast_test_predictions.csv",
        mime="text/csv",
        width="stretch",
    )
    c_b.download_button(
        "下载多工作表 Excel 分析报告（.xlsx）",
        data=excel_bytes,
        file_name="pv_forecast_analysis_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    fp = f"{res['feature_mode']}|{res['summary_test']['MAE后处理_kW'].round(8).tolist()}|{int(test_mask.sum())}"
    html_bytes = _cached_html_report(
        ds,
        test_mask,
        res,
        phys,
        params,
        fp,
        f"{FEATURE_MODE_LABELS[res['feature_mode']]}｜测试集 {int(test_mask.sum())} 小时｜自包含离线报告",
        "气象输入：JMA GSM 提前24h预报（Open-Meteo Previous Runs API）；目标驱动：ERA5 再分析（Open-Meteo Archive API）。",
    )
    st.download_button(
        "下载离线自包含 HTML 报告（内嵌高清中文 PNG，可直接打印 PDF）",
        data=html_bytes,
        file_name="pv_forecast_report.html",
        mime="text/html",
        width="stretch",
    )


@st.cache_data(show_spinner=False)
def _prob_benchmark_cached(
    ds: pd.DataFrame,
    phys: PhysicsParams,
    params: ModelParams,
    feature_mode: str,
    nc: float,
    thr: float,
    train_ratio: float,
) -> dict[str, Any]:
    """Cache probabilistic benchmark (daylight quantile HGB + Mondrian conformal + walk-forward + ramp)."""
    return run_probabilistic_benchmark(
        ds,
        phys,
        params,
        feature_mode=feature_mode,
        nominal_coverage=nc,
        ramp_threshold_pct=thr,
        walk_splits=3,
        train_ratio=train_ratio,
    )


def _tab_probabilistic_content(bundle: dict[str, Any]) -> None:
    """Render probabilistic interval, conformal calibration, walk-forward and ramp early-warning tab."""
    ds = bundle["dataset"]
    phys = bundle["phys"]
    params = bundle["params"]
    feature_mode = str(bundle["result"]["feature_mode"])
    ts = pd.DatetimeIndex(ds["timestamp"])
    n_pre2024 = int((ts < pd.Timestamp("2024-01-01")).sum())
    n_2024 = int((ts >= pd.Timestamp("2024-01-01")).sum())

    st.markdown("#### 概率区间预测 · 昼/夜分组保形校准 · 滚动起点回测 · 爬坡预警")
    if len(ds) < 20000 or n_pre2024 < 1000 or n_2024 < 200:
        st.info(
            f"当前序列共 {len(ds)} 小时（2024 年前 {n_pre2024} h、2024 年起 {n_2024} h）。"
            "严格的昼/夜分组保形校准要求 2024 年前校准样本充足、且 2024 年独立测试集 ≥ 200h，"
            "因此小样本上传重训模式下自动跳过该模块（不会编造覆盖率指标）。切换到内置公开双源基准可查看完整评估。"
        )
        return

    c1, c2, c3 = st.columns(3)
    nc = float(c1.slider("保形目标名义覆盖率", 0.80, 0.95, 0.90, 0.05))
    thr = float(c2.slider("爬坡阈值（占额定交流容量比例）", 0.10, 0.40, 0.20, 0.05))
    tr_ratio = float(c3.slider("历史池训练/校准划分比例", 0.50, 0.90, 0.80, 0.05))

    try:
        with st.spinner(
            "正在训练白天分位数模型并执行昼/夜分组保形校准与 3 折滚动回测（首次约 20 秒，已缓存）……"
        ):
            res = _prob_benchmark_cached(ds, phys, params, feature_mode, nc, thr, tr_ratio)
    except ValueError as exc:
        st.info(f"当前参数下样本切分不满足概率校准最小样本约束：{exc}")
        return

    df_it = res["interval_table"]
    row_cqr = df_it.iloc[4]
    pt = res["point_table"]
    mae_p50 = float(pt.iloc[1]["mae_kw"])
    mae_pers = float(pt.iloc[0]["mae_kw"])
    skill = (1.0 - mae_p50 / mae_pers) * 100.0 if mae_pers > 0 else 0.0
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("白天分位数P50_MAE", f"{mae_p50:.4f} kW")
    k2.metric("P50相对持续法MAE技巧", f"{skill:.2f}%")
    k3.metric("昼间CQR白天PICP", f"{row_cqr['白天PICP_pct']:.2f}%")
    k4.metric("昼间CQR区间得分Winkler", f"{row_cqr['Winkler区间得分_kW']:.3f} kW")

    st.latex(
        r"L_\tau(y, q) = \max\big(\tau(y-q),\, (\tau-1)(y-q)\big), \qquad \delta = Q_{k}\!\left(\max(l_i-y_i,\, y_i-u_i)\right)"
    )
    st.caption(
        "核心方法边界：① 分位数 HGB 只在训练集白天时段（is_night=False）拟合（防止夜间大量精确零值使 pinball 中位数塌陷为 0），"
        "夜间区间由物理规则锁死为 [0,0]；② 保形 δ 只在验证集（2024 年前）白天子集上计算，绝不接触 2024 年测试标签；"
        "③ 同时报告『白天 PICP』和『总体 PICP』，避免夜间 100% 覆盖掩盖白天欠覆盖。"
    )
    st.info(
        f"本组参数实测：朴素全局 CQR 修正量 δ = {res['delta_cqr_naive_kw']:.4f} kW（受零点原子质量钉住），"
        f"而昼/夜分组 CQR 修正量 δ = {res['delta_cqr_kw']:.4f} kW，"
        f"使白天 PICP 从未校准的 {df_it.iloc[0]['白天PICP_pct']:.2f}% 调整到 {row_cqr['白天PICP_pct']:.2f}%（目标 {nc * 100:.0f}%）。"
    )

    det = res["test_detail"]
    max_start_day = max(1, len(det) // 24 - 14)
    d_start = st.slider(
        "测试集区间展示起始日（第几天，每次 14 天窗口）", 1, max_start_day, min(20, max_start_day), 1
    )
    s0 = (int(d_start) - 1) * 24
    sub_d = det.iloc[s0 : s0 + 24 * 14]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub_d["timestamp"], y=sub_d["raw_hi_kw"], mode="lines", line={"width": 0}, showlegend=False
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub_d["timestamp"],
            y=sub_d["raw_lo_kw"],
            fill="tonexty",
            fillcolor="rgba(150,150,150,0.22)",
            mode="lines",
            line={"width": 0},
            name="未校准原始区间",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub_d["timestamp"], y=sub_d["cqr_hi_kw"], mode="lines", line={"width": 0}, showlegend=False
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub_d["timestamp"],
            y=sub_d["cqr_lo_kw"],
            fill="tonexty",
            fillcolor="rgba(31,119,180,0.18)",
            mode="lines",
            line={"width": 0},
            name="昼/夜分组 CQR 校准区间",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub_d["timestamp"],
            y=sub_d["y_true_kw"],
            mode="lines",
            line={"color": "#d62728", "width": 2},
            name="真实参考功率",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sub_d["timestamp"],
            y=sub_d["p50_kw"],
            mode="lines",
            line={"color": "#1f77b4", "dash": "dash"},
            name="P50 点预测",
        )
    )
    fig.update_layout(
        title=f"测试集 14 天区间覆盖对比（昼/夜分组 CQR δ = {res['delta_cqr_kw']:.3f} kW；夜间物理锁定 0）",
        yaxis_title="功率（kW）",
        xaxis_title="时间",
        height=460,
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown("**6 种区间方法同口径对比（总体/白天/夜间覆盖率、宽度与 Winkler 区间得分）**")
    st.dataframe(df_it.round(3), width="stretch", hide_index=True)
    st.markdown("**白天分天气预报云量分组的覆盖率（条件覆盖视角，诚实披露分组残差）**")
    st.dataframe(res["by_weather_coverage"].round(3), width="stretch", hide_index=True)
    st.markdown("**点预测精度（测试集）与光伏爬坡事件预警能力**")
    st.dataframe(pt.round(4), width="stretch", hide_index=True)
    st.dataframe(res["ramp_table"].round(4), width="stretch", hide_index=True)
    st.markdown("**扩展窗（Expanding Window）3 折滚动起点回测（训练 < 校准 < 测试严格时间顺序）**")
    st.dataframe(res["walk_forward"].round(3), width="stretch", hide_index=True)

    ws = res["walk_forward_summary"]
    md_report = (
        "# 光伏概率预测与保形校准评估报告\n\n"
        f"- 任务口径：`{feature_mode}`；名义覆盖率：{nc:.2f}；爬坡阈值比例：{thr:.2f}\n"
        f"- P50 全测试集 MAE：{mae_p50:.4f} kW（24h 持续法 {mae_pers:.4f} kW，MAE 技巧评分 {skill:.2f}%）\n"
        f"- 未校准白天 PICP：{df_it.iloc[0]['白天PICP_pct']:.2f}%；昼/夜分组 CQR 白天 PICP：{row_cqr['白天PICP_pct']:.2f}%\n"
        f"- 昼/夜分组 CQR 白天宽度：{row_cqr['白天平均宽度_kW']:.3f} kW；Winkler 得分：{row_cqr['Winkler区间得分_kW']:.3f} kW\n"
        f"- 3 折滚动回测：平均 MAE {ws['mae_mean_kw']:.4f} kW，平均技巧评分 {ws['skill_mean_pct']:.2f}%，"
        f"昼间 CQR 白天 PICP 范围 [{ws['day_picp_min_pct']:.2f}%, {ws['day_picp_max_pct']:.2f}%]\n\n"
        "> 数据声明：NWP 为 Open-Meteo JMA GSM 提前 24h 预报（CC BY 4.0）；目标功率为 ERA5 气象驱动的物理参考功率（非真实电站 SCADA）。\n"
    )
    d1, d2 = st.columns(2)
    d1.download_button(
        "下载区间校准对比 CSV",
        to_csv_bytes(df_it),
        "probabilistic_interval_comparison.csv",
        "text/csv",
        width="stretch",
    )
    d2.download_button(
        "下载测试集逐时区间明细 CSV",
        to_csv_bytes(det),
        "probabilistic_test_hourly_detail.csv",
        "text/csv",
        width="stretch",
    )
    d3, d4 = st.columns(2)
    d3.download_button(
        "下载概率评估多表 Excel 工作簿",
        to_excel_bytes(
            {
                "区间方法对比": df_it,
                "白天分天气覆盖": res["by_weather_coverage"],
                "点预测精度": pt,
                "爬坡预警指标": res["ramp_table"],
                "滚动回测各折": res["walk_forward"],
                "测试集逐时明细": det,
            }
        ),
        "pv_probabilistic_conformal_report.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    d4.download_button(
        "下载概率评估 Markdown 报告",
        md_report.encode("utf-8"),
        "probabilistic_report.md",
        "text/markdown",
        width="stretch",
    )


@st.cache_data(show_spinner=False)
def _quantile_ramp_pit_cached(
    ds: pd.DataFrame,
    phys: PhysicsParams,
    params: ModelParams,
    feature_mode: str,
    thr_pct: float,
    max_iter: int,
) -> dict[str, Any]:
    """Cache quantile_ramp multi-quantile calibration and direct ramp distribution benchmark."""
    from pv_forecast.quantile_ramp_pit import run_quantile_ramp_pit_benchmark

    return run_quantile_ramp_pit_benchmark(
        ds,
        phys,
        params,
        feature_mode=feature_mode,
        ramp_threshold_pct=thr_pct,
        train_ratio=0.8,
        max_iter=max_iter,
    )


def _render_quantile_ramp_pit_content(bundle: dict[str, Any]) -> None:
    """Render quantile_ramp quantile calibration (PIT diagnostics) and direct ΔP probabilistic ramp tab."""
    from sklearn.metrics import precision_recall_curve

    from pv_forecast.reporting import setup_cjk_font

    setup_cjk_font()
    ds = bundle["dataset"]
    phys = bundle["phys"]
    params = bundle["params"]
    feature_mode = str(bundle["result"]["feature_mode"])
    ts = pd.DatetimeIndex(ds["timestamp"])
    n_pre2024 = int((ts < pd.Timestamp("2024-01-01")).sum())
    n_2024 = int((ts >= pd.Timestamp("2024-01-01")).sum())

    st.markdown("#### 逐分位残差校准与 PIT 诊断 · 直接一阶差分 ΔP 概率分布建模（爬坡预警跃迁）")
    if len(ds) < 20000 or n_pre2024 < 1000 or n_2024 < 200:
        st.info(
            f"当前序列共 {len(ds)} 小时（2024 年前 {n_pre2024} h、2024 年起 {n_2024} h）。本模块需充足验证集白天样本与 "
            "2024 年独立测试集（≥200h），因此小样本上传重训模式下自动跳过（不编造校准或预警指标）。切换到内置公开双源基准可查看完整评估。"
        )
        return

    c1, c2 = st.columns(2)
    thr_pct = float(c1.slider("直接爬坡概率模型预警阈值比例", 0.12, 0.30, 0.20, 0.01))
    max_iter = int(c2.slider("分位数 HGB 迭代轮数（首次计算约 30–50 秒）", 80, 200, 120, 20))

    with st.spinner(
        "正在以单线程确定性方式拟合水平分位与直接 ΔP 分位模型（共 14 个 HGB），并计算 PIT 与 PR 曲线……"
    ):
        res = _quantile_ramp_pit_cached(ds, phys, params, feature_mode, thr_pct, max_iter)

    cal = res["calibration_summary"]
    ramp = res["ramp_table"]
    r_p50 = ramp[ramp["爬坡策略"].str.contains("固定物理阈值, 上轮基线")].iloc[0]
    r_dir = ramp[ramp["爬坡策略"] == "直接爬坡分位概率触发(验证集优选阈值)"].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "白天7分位平均覆盖绝对误差",
        f"{cal['mean_abs_quantile_coverage_err_calibrated']:.4f}",
        delta=f"较原始降 {cal['mean_abs_err_reduction_pct']:.1f}%",
    )
    k2.metric(
        "PIT KS 距离（校准后）", f"{cal['pit_ks_calibrated']:.4f}", delta=f"原始 {cal['pit_ks_raw']:.4f}"
    )
    k3.metric(
        "直接ΔP概率 PR-AUC",
        f"{r_dir['PR_AUC平均精度']:.4f}",
        delta=f"vs P50基线 {r_dir['PR_AUC平均精度'] - r_p50['PR_AUC平均精度']:+.4f}",
    )
    k4.metric(
        "直接ΔP概率 测试Recall",
        f"{r_dir['测试集Recall']:.4f}",
        delta=f"vs P50固定阈值 {r_dir['测试集Recall'] - r_p50['测试集Recall']:+.4f}",
    )

    st.caption(
        f"原始分位交叉率：全时段 {cal['raw_quantile_crossing_share_all_pct']:.2f}%、白天 {cal['raw_quantile_crossing_share_daylight_pct']:.2f}%。"
        f"诚实提示：校准使逐点覆盖误差下降、PIT KS 距离 {cal['pit_ks_raw']:.4f}→{cal['pit_ks_calibrated']:.4f}（未同步改善，README 已给出统计解释）；"
        f"直接概率 PR-AUC 显著高于 P50 差分，但同在验证集优选 F1 阈值下测试 F1 未必超过 P50 差分调阈消融——请看下方完整对照表。"
    )
    st.markdown("**7 分位可靠性明细（白天测试集）**")
    st.dataframe(res["reliability_table"].round(4), width="stretch", hide_index=True)
    st.markdown("**6 种爬坡预警策略统一口径对照（严格区分阈值规则）**")
    st.dataframe(ramp.round(4), width="stretch", hide_index=True)

    rel = res["reliability_table"]
    f1, a1 = plt.subplots(figsize=(7.2, 3.8))
    a1.plot([0, 1], [0, 1], "k--", lw=1.1, label="理想 y=x")
    a1.plot(rel["名义分位tau"], rel["原始白天经验覆盖"], "o--", color="#E45756", label="原始白天覆盖")
    a1.plot(rel["名义分位tau"], rel["校准后白天经验覆盖"], "s-", color="#4C78A8", label="校准后白天覆盖")
    a1.set_xlabel("名义分位 τ")
    a1.set_ylabel("白天实际经验覆盖率")
    a1.set_title("白天分位可靠性曲线（重排+偏移校准前后）")
    a1.legend(fontsize=8)
    a1.grid(alpha=0.25)
    f1.tight_layout()
    st.pyplot(f1, clear_figure=True, width="stretch")
    plt.close(f1)

    det = res["test_detail"]
    thr_kw = float(res["ramp_threshold_kw"])
    dt = np.diff(det["y_true_kw"].to_numpy(dtype=float))
    y_ev = (dt >= thr_kw) | (dt <= -thr_kw)
    s_p50 = np.abs(np.diff(det["p50_raw_kw"].to_numpy(dtype=float)))
    s_dir = det["direct_prob_ramp"].to_numpy(dtype=float)[1:]
    pr, rc1, _ = precision_recall_curve(y_ev, s_p50)
    pr2, rc2, _ = precision_recall_curve(y_ev, s_dir)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=rc1,
            y=pr,
            mode="lines",
            name=f"P50 差分幅值 (AP={r_p50['PR_AUC平均精度']:.4f})",
            line={"color": "#4C78A8", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=rc2,
            y=pr2,
            mode="lines",
            name=f"直接ΔP概率 (AP={r_dir['PR_AUC平均精度']:.4f})",
            line={"color": "#E45756", "width": 2},
        )
    )
    fig.update_layout(
        title="测试集爬坡事件 Precision–Recall 曲线（阈值无关排序能力）",
        xaxis_title="召回率 Recall",
        yaxis_title="精确率 Precision",
        height=420,
    )
    st.plotly_chart(fig, width="stretch")

    report_md = (
        "# 多分位校准与直接爬坡分布建模评估报告\n\n"
        f"- 白天 7 分位平均覆盖绝对误差：{cal['mean_abs_quantile_coverage_err_raw']:.6f} → {cal['mean_abs_quantile_coverage_err_calibrated']:.6f}（下降 {cal['mean_abs_err_reduction_pct']:.2f}%）\n"
        f"- PIT KS 距离：{cal['pit_ks_raw']:.5f} → {cal['pit_ks_calibrated']:.5f}（如实报告，未改善）\n"
        f"- 直接 ΔP 概率 PR-AUC = {r_dir['PR_AUC平均精度']:.4f}（F1={r_dir['测试集F1']:.4f}, R={r_dir['测试集Recall']:.4f}），P50 固定阈值基线 PR-AUC = {r_p50['PR_AUC平均精度']:.4f}（F1={r_p50['测试集F1']:.4f}, R={r_p50['测试集Recall']:.4f}）\n"
        f"- 基准版本间 P50 固定阈值对账最大差 = {res['crosscheck_p50_fixed_threshold_max_diff_vs_baseline']:.1e}\n\n"
        + ramp.to_string(index=False)
    )
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "下载6种爬坡策略对照 CSV",
        to_csv_bytes(ramp),
        "ramp_strategies_quantile.csv",
        "text/csv",
        width="stretch",
    )
    d2.download_button(
        "下载分位校准明细 Excel",
        to_excel_bytes({"分位可靠性": res["reliability_table"], "爬坡策略对照": ramp}),
        "quantile_calibration_quantile_ramp.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )
    d3.download_button(
        "下载直接爬坡建模评估报告 Markdown",
        report_md.encode("utf-8"),
        "quantile_ramp_pit_report.md",
        "text/markdown",
        width="stretch",
    )


def _render_public_tabs(bundle: dict[str, Any]) -> None:
    t1, t2, t3, t4, t5, t6, t7 = st.tabs(
        [
            "预测概览与典型日",
            "模型精度与物理后处理",
            "特征重要性",
            "误差归因分析",
            "数据导出与报告下载",
            "概率区间与保形校准",
            "直接爬坡建模与分位校准",
        ]
    )
    with t1:
        _render_overview_and_overall_metrics(bundle)
    with t2:
        _tab_metrics_content(bundle)
    with t3:
        _tab_fi_content(bundle)
    with t4:
        _tab_error_content(bundle)
    with t5:
        _tab_export_content(bundle)
    with t6:
        _tab_probabilistic_content(bundle)
    with t7:
        _render_quantile_ramp_pit_content(bundle)


def _render_upload(bundle_up: dict[str, Any], cfg: dict[str, Any]) -> None:
    if bundle_up["kind"] == "upload_retrain":
        up_info = bundle_up["upload_info"]
        st.subheader("上传 CSV 清洗与切分重训结果")
        st.caption(
            f"清洗摘要：样本 {up_info['rows']} 小时；去重 {up_info['duplicates_removed']} 行；"
            f"坏时间戳剔除 {up_info['bad_timestamps_removed']} 行；短缺口插值 {up_info['interpolated_cells']} 格；"
            f"风速处理：{up_info['wind_unit_handling']}。目标口径：{bundle_up['result']['target_provenance']}。"
        )
        _render_public_tabs(bundle_up)
        return

    up_info = bundle_up["upload_info"]
    has_y = bundle_up["has_y"]
    st.subheader("上传数据直接预测结果（使用内置公开训练期预训练模型）")
    st.info(
        f"模型从未在你上传的数据上拟合参数（训练只用公开数据 2022–2023 训练段）。"
        f"预测小时数：**{len(bundle_up['dataset'])} 小时**；清洗去重 {up_info['duplicates_removed']} 行、"
        f"插值 {up_info['interpolated_cells']} 格。{up_info['wind_unit_handling']}。"
    )
    if has_y:
        st.caption("已识别到上传文件中的功率真值列，下方误差指标基于上传真值逐时计算（成对非缺失样本）。")
        st.dataframe(bundle_up["summary"].round(4), width="stretch", hide_index=True)
    else:
        st.warning(
            "上传文件未包含功率真值列（如 power_kw 或 实际功率），**只输出预测功率，不计算也不编造误差指标**。如需评估请补充功率列。"
        )

    ds = bundle_up["dataset"]
    n_show = min(len(ds), 24 * 14)
    st.plotly_chart(
        charts.plot_forecast_window(
            ds["timestamp"].iloc[:n_show],
            ds["y_true_kw"].to_numpy(dtype=float)[:n_show] if has_y else np.full(n_show, np.nan),
            {k: np.asarray(v)[:n_show] for k, v in bundle_up["pred_post"].items()},
            ds["is_night"].to_numpy(dtype=bool)[:n_show],
            title=f"上传时段前 {n_show} 小时预测曲线（模型输出）",
            y_label="功率（kW）",
        ),
        width="stretch",
    )

    detail = pd.DataFrame(
        {
            "时间": ds["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S"),
            "是否夜间": ds["is_night"].map({True: "是", False: "否"}),
            "预报云量_pct": ds["fc_cloudcover"],
        }
    )
    if has_y:
        detail["目标功率_kW"] = np.round(ds["y_true_kw"].to_numpy(dtype=float), 4)
    for key in MODEL_ORDER:
        detail[f"{MODEL_LABELS[key]}_预测_kW"] = np.round(bundle_up["pred_post"][key], 4)
        detail[f"{MODEL_LABELS[key]}_原始未后处理_kW"] = np.round(bundle_up["pred_raw"][key], 4)

    st.dataframe(detail.head(500), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button(
        "下载全部时段预测结果 CSV",
        data=to_csv_bytes(detail),
        file_name="upload_forecast_predictions.csv",
        mime="text/csv",
        width="stretch",
    )
    sheets = {"预测结果明细": detail}
    if has_y and not bundle_up["summary"].empty:
        sheets["误差指标汇总"] = bundle_up["summary"].round(6)
    c2.download_button(
        "下载预测结果 Excel",
        data=to_excel_bytes(sheets),
        file_name="upload_forecast_predictions.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        width="stretch",
    )


def main() -> None:
    """Streamlit app entry point."""
    st.set_page_config(page_title="光伏功率预测平台（NWP 日前驱动）", page_icon="☀️", layout="wide")
    st.title("☀️ 光伏功率预测平台：日前 NWP 驱动与防泄漏验证")
    st.markdown(
        "**纯软件能源预测项目** ｜ 输入：JMA GSM 提前 24h 数值天气预报（云量/气温/湿度/风速）+ 天文几何 ｜ "
        "方法：持续法 / Ridge 线性回归 vs 随机森林 / 梯度提升（HGB）+ 物理约束后处理"
    )
    st.warning(
        "**数据真实性与边界声明（请务必阅读）**：① 气象输入为 Open-Meteo 公开的 JMA GSM **提前 24 小时预报值**"
        "（Previous Runs `_previous_day1` 口径，2022–2024 零缺失）与 ERA5 再分析气象（CC BY 4.0，署名 Weather data by Open-Meteo.com）；"
        "② 默认目标功率是 **ERA5 实际气象驱动的物理模型参考功率（含固定种子云瞬变与降额扰动），并非真实电站 SCADA 实测功率**——"
        "功率公式、参数与随机种子在 README 全部公开可手算；上传自带 `power_kw` 列的数据时则使用你的功率真值。",
        icon="ℹ️",
    )

    cfg = _render_sidebar()
    train_ratio = float(cfg["train_ratio"])
    phys = cfg["phys"]
    params = cfg["params"]
    feature_mode = cfg["feature_mode"]

    public_base = _run_public_benchmark_cached(phys, params, train_ratio, feature_mode)

    if cfg["data_source"] == "内置公开双源基准（推荐）":
        _render_public_tabs(public_base)
        return

    if not cfg.get("uploaded_bytes"):
        st.info("请在左侧侧边栏上传 CSV 文件（或先下载下方示例模板查看格式后上传测试）。")
        st.download_button(
            "下载示例 CSV 模板（720h，含参考功率列）",
            data=_template_csv_cached(),
            file_name="pv_forecast_example_template_202406.csv",
            mime="text/csv",
            width="stretch",
        )
        st.markdown(
            "**必需列（中英文列名均可）**：`timestamp/时间`、`temperature_2m/气温`、`relative_humidity_2m/湿度`、"
            "`wind_speed_10m/风速`（默认 km/h，列名含 m/s 自动乘 3.6）、`cloudcover/云量`。\n\n"
            "**可选列**：`shortwave_radiation`(GHI)、`direct_normal_irradiance`(DNI)、`diffuse_radiation`(DHI)。"
            "若提供 `power_kw` 功率真值列，目标直接使用你的功率列；若无功率列但有完整 GHI/DNI/DHI，则用物理参考模型生成演示目标。"
        )
        return

    up_bytes: bytes = cfg["uploaded_bytes"]
    upload_mode = cfg["upload_mode"]
    try:
        raw_up = pd.read_csv(io.BytesIO(up_bytes))
        if upload_mode == "retrain":
            bundle_up = _run_upload_retrain_cached(
                up_bytes, cfg["power_col"], phys, params, train_ratio, feature_mode
            )
            _render_upload(bundle_up, cfg)
        else:
            clean, up_info = normalize_uploaded_weather(raw_up, power_col_override=cfg["power_col"])
            if feature_mode == FEATURE_MODE_POSTHOC and not up_info["has_full_irradiance"]:
                st.error(
                    "后验教学对照模式需要上传完整 GHI/DNI/DHI 辐照列；请切换为默认的“日前 NWP”口径，或上传含完整辐照列的 CSV。"
                )
                return
            up_res = _predict_on_upload_with_pretrained(clean, up_info, phys, feature_mode, public_base)
            _render_upload(up_res, cfg)
    except Exception as exc:
        st.error(f"上传 CSV 处理失败：{exc}")
        st.caption("请核对列名、单位（风速默认 km/h）与连续时间格式，或下载页面中的示例 CSV 模板对照修改。")


if __name__ == "__main__":
    main()
