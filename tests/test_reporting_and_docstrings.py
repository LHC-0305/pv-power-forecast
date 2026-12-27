"""Export safety, matplotlib CJK font self-sufficiency, figure cleanup and docstring quality tests."""

from __future__ import annotations

import inspect
import io
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
import pytest

from pv_forecast import config, data, models, physics, plots, reporting, solar
from pv_forecast.config import ModelParams, PhysicsParams
from pv_forecast.data import (
    build_upload_template_df,
    normalize_uploaded_weather,
    prepare_forecast_dataset,
    split_uploaded_chronological,
)
from pv_forecast.models import build_postprocessed_all, predict_ml_models, regression_metrics, run_benchmark
from ui import charts as ui_charts

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_csv_and_excel_formula_injection_protection():
    df = pd.DataFrame(
        {
            "名称": ["正常项", "=SUM(1,2)", "+cmd", "-2+3", "@import"],
            "数值": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    csv_bytes = reporting.to_csv_bytes(df)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel Chinese display
    loaded_csv = pd.read_csv(io.BytesIO(csv_bytes))
    assert loaded_csv["名称"].tolist()[1:] == ["'=SUM(1,2)", "'+cmd", "'-2+3", "'@import"]
    assert loaded_csv["名称"].tolist()[0] == "正常项"

    xlsx_bytes = reporting.to_excel_bytes(
        {"测试/非法[表]名超过三十一个字符长度限制自动截断": df, "第二表": df}
    )
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes), data_only=False)
    assert len(wb.sheetnames) == 2
    assert len(set(wb.sheetnames)) == 2
    for sname in wb.sheetnames:
        assert len(sname) <= 31
        assert not any(ch in sname for ch in "[]:*?/\\")
    ws = wb[wb.sheetnames[0]]
    assert ws["A2"].value == "正常项"
    for r in range(3, 7):
        v = ws[f"A{r}"].value
        assert isinstance(v, str) and v.startswith("'")


def test_html_report_xss_escape_self_contained_and_deterministic():
    before = set(plt.get_fignums())
    fig = plt.figure(figsize=(3, 2))
    plt.plot([0, 1], [0, 1])
    tables = [
        ("测试表 <script>", pd.DataFrame({"列<script>": ["<img src=x onerror=1>", 1.2345], "B": [1, None]}))
    ]
    try:
        h1 = reporting.html_report_bytes(
            "报告<title>X</title>",
            "副标题 & <b>粗体</b>",
            [("指标<script>", "1.00")],
            [("图1<script>", fig)],
            tables,
            ["注释：<script>alert(1)</script>", "2) 正常说明"],
        )
        h2 = reporting.html_report_bytes(
            "报告<title>X</title>",
            "副标题 & <b>粗体</b>",
            [("指标<script>", "1.00")],
            [("图1<script>", fig)],
            tables,
            ["注释：<script>alert(1)</script>", "2) 正常说明"],
        )
    finally:
        plt.close(fig)
    assert set(plt.get_fignums()) == before
    text = h1.decode("utf-8")
    assert h1 == h2  # byte-identical deterministic output (no wall-clock timestamps)
    assert "<script>alert(1)</script>" not in text
    assert "&lt;script&gt;" in text
    assert 'src="data:image/png;base64,' in text
    assert "<script src=" not in text.lower()
    assert 'rel="stylesheet"' not in text.lower()


def test_all_static_figures_self_configure_cjk_font_and_render_without_glyph_warnings(
    dataset, default_result, phys
):
    """Reset matplotlib rcParams to defaults before calling every fig_* builder.

    pytest's filterwarnings=['error'] turns any 'Glyph ... missing from font(s)' UserWarning into a
    hard failure — so saving every figure here proves Chinese labels never render as tofu boxes.
    """
    res = default_result
    before_figs = set(plt.get_fignums())
    plt.rcdefaults()  # deliberately wipe CJK font configuration
    builders = [
        lambda: plots.fig_typical_days_forecast(
            dataset, res["masks"]["test"], res["pred_post"], phys.ac_capacity_kw
        ),
        lambda: plots.fig_metrics_comparison(res["summary_test"]),
        lambda: plots.fig_feature_importance(res["feature_importance"], top_n=10),
        lambda: plots.fig_error_analysis(res["by_weather"], res["by_season"]),
    ]
    try:
        for make_fig in builders:
            plt.rcdefaults()
            fig = make_fig()
            assert (
                "DejaVu Sans" not in plt.rcParams["font.sans-serif"][:1]
                or plt.rcParams["font.sans-serif"][0] != "DejaVu Sans"
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=90)
            assert buf.getbuffer().nbytes > 10_000
            plt.close(fig)
    finally:
        for fnum in set(plt.get_fignums()) - before_figs:
            plt.close(fnum)
    assert set(plt.get_fignums()) == before_figs


def test_pure_plotly_ui_chart_factories_return_valid_figures(dataset, masks):
    res_masks = masks["test"]
    sub = dataset.loc[res_masks].iloc[:96]
    dummy = {k: np.linspace(0, 50, len(sub)) for k in ("persistence", "ridge", "random_forest", "hgb")}
    f1 = ui_charts.plot_forecast_window(
        sub["timestamp"], sub["y_true_kw"].to_numpy(), dummy, sub["is_night"].to_numpy()
    )
    assert len(f1.data) == 5

    s_df = pd.DataFrame(
        {
            "模型代码": ["persistence", "ridge", "random_forest", "hgb"],
            "MAE原始_kW": [4.2, 5.1, 2.2, 2.4],
            "MAE后处理_kW": [4.2, 3.6, 2.2, 2.4],
            "RMSE后处理_kW": [10.1, 6.9, 5.1, 5.4],
        }
    )
    assert len(ui_charts.plot_metrics_bars(s_df).data) == 3
    fi_df = pd.DataFrame(
        {
            "特征中文名": ["a", "b"],
            "Ridge重要度": [1.0, 0.5],
            "随机森林重要度": [2.0, 0.6],
            "HGB重要度": [1.8, 0.4],
        }
    )
    assert len(ui_charts.plot_feature_importance(fi_df).data) == 3
    bw = pd.DataFrame({"天气类型": ["晴天（云量<30%）"], "模型代码": ["hgb"], "MAE_kW": [2.0]})
    bs = pd.DataFrame({"季节": ["春季"], "模型代码": ["hgb"], "MAE_kW": [2.0]})
    assert len(ui_charts.plot_error_breakdown(bw, bs).data) == 8
    assert (
        ui_charts.plot_actual_vs_predicted(np.array([0.0, 10.0]), np.array([0.0, 9.0]), capacity_kw=10.0)
        is not None
    )


def test_template_roundtrip_exact_match_on_pairwise_finite_masks(dataset, nwp_df, weather_df, phys):
    """Downloaded template re-uploaded through cleaner must yield identical model predictions."""
    params = ModelParams(
        rf_n_estimators=25, rf_max_depth=8, hgb_max_iter=40, perm_sample_size=200, perm_repeats=2
    )
    masks = data.split_time_series(dataset, train_ratio=0.8)
    models_dict = models.fit_ml_models(
        dataset.loc[masks["train"], dataset_cols(dataset)],
        dataset.loc[masks["train"], "y_true_kw"].to_numpy(),
        params,
        dataset_cols(dataset),
    )
    tdf = build_upload_template_df(nwp_df, weather_df, phys, start_date="2024-06-01", hours=720)
    clean, _ = normalize_uploaded_weather(pd.read_csv(io.BytesIO(reporting.to_csv_bytes(tdf))))
    ds_up = prepare_forecast_dataset(clean, phys, obs_weather=None, power_kw=clean["power_kw"].to_numpy())
    cols = dataset_cols(dataset)
    raw_ml_up = predict_ml_models(models_dict, ds_up[cols], cols)
    post_up = build_postprocessed_all(
        {"persistence": ds_up["power_lag_24"].to_numpy(), **raw_ml_up},
        ds_up["is_night"].to_numpy(),
        phys.ac_capacity_kw,
    )
    raw_ml_pub = predict_ml_models(
        models_dict,
        dataset.loc[dataset["timestamp"].between("2024-06-01", "2024-06-30 23:00:00"), cols],
        cols,
    )
    jun_idx = np.where(dataset["timestamp"].between("2024-06-01", "2024-06-30 23:00:00"))[0]
    post_pub = build_postprocessed_all(
        {"persistence": dataset["power_lag_24"].to_numpy()[jun_idx], **raw_ml_pub},
        dataset["is_night"].to_numpy()[jun_idx],
        phys.ac_capacity_kw,
    )
    y = ds_up["y_true_kw"].to_numpy()
    for k in ("persistence", "ridge", "random_forest", "hgb"):
        fin = np.isfinite(post_up[k])
        m_up = regression_metrics(y[fin], post_up[k][fin], phys.ac_capacity_kw)
        m_pub = regression_metrics(y[fin], post_pub[k][fin], phys.ac_capacity_kw)
        assert abs(m_up["mae_kw"] - m_pub["mae_kw"]) < 1e-10


def dataset_cols(ds: pd.DataFrame) -> list[str]:
    from pv_forecast.config import FEATURE_COLUMNS_NWP

    return FEATURE_COLUMNS_NWP


def test_custom_masks_validation_and_uploaded_split():
    ds = pd.DataFrame(
        {
            "timestamp": pd.date_range("2025-01-01", periods=600, freq="h"),
            "y_true_kw": np.abs(np.sin(np.arange(600) / 4.0) * 30.0),
            "obs_ghi": np.ones(600) * 200.0,
        }
    )
    m = split_uploaded_chronological(ds, train_ratio=0.8)
    assert int(m["train"].sum()) + int(m["val"].sum()) + int(m["test"].sum()) == len(ds)
    with pytest.raises(ValueError, match="至少需要 360"):
        split_uploaded_chronological(ds.iloc[:100])

    bad_overlap = {k: v.copy() for k, v in m.items()}
    bad_overlap["test"][0] = True
    with pytest.raises(ValueError, match="重叠"):
        run_benchmark(
            ds.assign(obs_ghi=1.0),
            PhysicsParams(),
            ModelParams(rf_n_estimators=5, hgb_max_iter=5, perm_sample_size=20, perm_repeats=1),
            masks_override=bad_overlap,
        )


@pytest.mark.parametrize(
    "module",
    [config, solar, physics, data, models, plots, reporting, ui_charts],
    ids=[m.__name__ for m in (config, solar, physics, data, models, plots, reporting, ui_charts)],
)
def test_public_functions_and_classes_have_docstrings(module):
    for name, obj in inspect.getmembers(module):
        if name.startswith("_"):
            continue
        if inspect.isfunction(obj) or inspect.isclass(obj):
            if obj.__module__ != module.__name__:
                continue  # only check symbols defined in this module
            doc = (inspect.getdoc(obj) or "").strip()
            assert len(doc) >= 10, f"{module.__name__}.{name} 缺少规范 docstring（当前长度 {len(doc)}）"


def test_benchmark_json_documented_file():
    doc = json.loads((REPO_ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))
    assert "raw" in doc and "formatted" in doc and len(doc["check_strings"]) >= 20
