#!/usr/bin/env python3
"""Export probabilistic interval, conformal calibration and ramp benchmarks.

Usage:
    python scripts/export_advanced_benchmark.py          # recompute live, write PNGs/JSON/README block
    python scripts/export_advanced_benchmark.py --check  # fast offline consistency verification (stdlib only)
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
BENCHMARK_JSON = REPO_ROOT / "docs" / "benchmark_results.json"
README_PATH = REPO_ROOT / "README.md"

START_MARK = "<!-- ADVANCED_SECTION_START -->"
END_MARK = "<!-- ADVANCED_SECTION_END -->"

FIG_FILES = ("05_conformal_interval_coverage.png", "06_ramp_and_walkforward.png")


def _to_native(obj):
    """Convert numpy/pandas scalars and frames into JSON-native Python types."""
    import numpy as np
    import pandas as pd

    if isinstance(obj, pd.DataFrame):
        return [_to_native(r) for r in obj.to_dict(orient="records")]
    if isinstance(obj, pd.Series):
        return [_to_native(v) for v in obj.tolist()]
    if isinstance(obj, np.ndarray):
        return [_to_native(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_native(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def _fmt_cell(v: object, digits: int = 3) -> str:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        f = float(v)
        return "-" if math.isnan(f) else f"{f:.{digits}f}"
    return str(v)


def _md_table(rows: list[dict], cols: list[str], digits: int = 3, rename: dict | None = None) -> str:
    headers = [rename.get(c, c) if rename else c for c in cols]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(_fmt_cell(r.get(c), digits).replace("|", "\\|") for c in cols) + " |")
    return "\n".join(lines)


def check_existing() -> list[str]:
    """Offline verification using stdlib only: JSON -> README block, PNGs, math identities."""
    problems: list[str] = []
    if not BENCHMARK_JSON.exists():
        return ["缺少 docs/benchmark_results.json，请先运行 scripts/export_advanced_benchmark.py"]
    doc = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    adv = doc.get("advanced")
    if not isinstance(adv, dict):
        return [
            "docs/benchmark_results.json 缺少 advanced 顶层键，请运行 scripts/export_advanced_benchmark.py"
        ]
    readme = README_PATH.read_text(encoding="utf-8") if README_PATH.exists() else ""
    expected_block = f"{START_MARK}\n{adv['section_md'].strip()}\n{END_MARK}"
    m = re.search(re.escape(START_MARK) + r".*?" + re.escape(END_MARK), readme, flags=re.S)
    if not m or m.group(0) != expected_block:
        problems.append("README 的 ADVANCED_SECTION 区块与 benchmark_results.json 的 section_md 不一致")
    for s in adv.get("check_strings", []):
        if s not in readme:
            problems.append(f"README 缺少高级结果字符串：{s[:100]}")
    for fname in adv.get("png_files", []):
        p = IMAGE_DIR / fname
        if not p.exists() or p.stat().st_size < 10_000:
            problems.append(f"高级结果图缺失或体积异常：docs/images/{fname}")
        if f"docs/images/{fname}" not in readme:
            problems.append(f"README 未嵌入高级结果图：docs/images/{fname}")

    raw = adv.get("raw", {})
    it = raw.get("interval_table", [])
    if len(it) != 6:
        problems.append("interval_table 应为 6 行对比")
    for r in it:
        for k in ("总体PICP_pct", "白天PICP_pct", "夜间PICP_pct"):
            if not (0.0 <= r[k] <= 100.0):
                problems.append(f"PICP 超出 [0,100]：{r['区间方法']} {k}={r[k]}")
        if r["白天平均宽度_kW"] < 0 or r["Winkler区间得分_kW"] < 0:
            problems.append("区间宽度与 Winkler 得分不可为负")
    # Subset inclusion: Mondrian group quantile <= global quantile is NOT assumed;
    # Instead verify zero-atom property: naive CQR delta must equal Mondrian delta whenever naive == 0 and naive interval equals raw.
    if raw.get("delta_cqr_naive_kw") == 0.0 and len(it) >= 2:
        a, b = it[0], it[1]
        if not math.isclose(a["白天PICP_pct"], b["白天PICP_pct"], abs_tol=1e-9):
            problems.append("当朴素全局 CQR 的 δ=0 时，其覆盖率必须与未校准原始区间逐位相等")
    return problems


def _render_section_md(raw: dict) -> str:
    """Build README advanced section from live results."""
    it = raw["interval_table"]
    r_raw, r_ncqr, r_nsym, r_nsyc, r_cqr, r_wcqr = it
    pt = raw["point_table"]
    rp = raw["ramp_table"]
    wf = raw["walk_forward"]
    ws = raw["walk_forward_summary"]
    bw = raw["by_weather_coverage"]

    lines = [
        "## 深度方法升级：概率区间预测 · 保形校准（Split Conformal / CQR / Mondrian）· 爬坡预警（实测基准）",
        "",
        "> **本节所有数字、表格与图片由 `python scripts/export_advanced_benchmark.py` 从核心代码实时计算生成并自动写入**，"
        "同时写入 `docs/benchmark_results.json` 的 `advanced` 键与下列 PNG；运行 `python scripts/export_advanced_benchmark.py --check` "
        "可离线核验 JSON、README 与图片一致性（不影响上方原有确定性点预测基准）。",
        "",
        "### 1. 方法链路与严格的防泄漏切分",
        "",
        "1. **分位数回归森林梯度提升（Quantile HistGradientBoosting）**：使用 `loss='quantile'` 直接最小化 Pinball 损失训练 `τ ∈ {0.05, 0.5, 0.95}` 三个模型：",
        "   \\[ L_{\\tau}(y, \\hat{q}) = \\max\\big(\\tau(y - \\hat{q}),\\; (\\tau-1)(y - \\hat{q})\\big) \\]",
        "   **关键物理约束：只在训练集白天样本（`is_night == False`）上拟合分位数模型，夜间区间由物理常识直接锁死 `[0, 0]` kW**。",
        "   原因：光伏序列含大量精确零值，若白天/夜间混训，某些窗口内零值占比超过 50% 会使 pinball 中位数常数初值塌陷为 0，导致梯度在零点原子处停滞、模型全时段输出 0。",
        "2. **保形非一致性分数与有限样本精确分位数秩**：在独立校准集（验证集，2022–2023 历史池后段）上计算 CQR 非一致性分数 "
        "`s_i = max(l_i - y_i, y_i - u_i)`（允许负值，即自适应缩窄过宽区间！），取精确次序统计量秩：",
        "   \\[ \\delta = s_{(k)}, \\qquad k = \\min\\big(n_{cal},\\; \\max(1, \\lceil (n_{cal}+1)(1-\\alpha) \\rceil)\\big) \\]",
        "   校准后区间 `[l_i - δ, u_i + δ]` 由单调保形映射投影截断到 `[0, P_cap]`。在交换性假设下边际覆盖满足 `P(y ∈ C) >= 1 - α`（有限样本无分布假设保证）。",
        "3. **Mondrian（分组）保形**：按昼/夜物理条件分组独立校准（夜间 `δ=0` 且区间 `[0,0]`，白天用白天校准子集算 `δ`），"
        "避免夜间大量真值=0 的样本贡献 `s=0` 原子质量、把全局 `δ` 钉死在 0（见下方实测反例）。",
        "4. **切分纪律（无数据泄漏）**：按时间切分 `train < calibration(validation) < test(2024-01-01 ~ 2024-12-31)`，"
        "测试集标签只在最终评估时读取一次；事后气象特征（`posthoc`）不混入日前任务。滚动回测采用扩展窗（expanding window）：每一折严格满足拟合时间区间 < 保形校准区间 < 测试区间。",
        "",
        "### 2. 实测核心结果：为什么『总体 PICP 达标』是光伏零膨胀场景最大的陷阱",
        "",
        f"- **测试集白天样本占比**：{raw['daytime_share_test_pct']:.2f}%（另约一半小时是夜间物理零功率，任何把 `0` 包在区间内的模型夜间 PICP 自动为 100%）。",
        f"- **P50 点预测精度**：24h 持续法 MAE = **{pt[0]['mae_kw']:.4f} kW**（RMSE {pt[0]['rmse_kw']:.4f} kW，R² {pt[0]['r2']:.4f}）；"
        f"白天分位数 HGB-P50 全测试集 MAE = **{pt[1]['mae_kw']:.4f} kW**（RMSE **{pt[1]['rmse_kw']:.4f} kW**，R² **{pt[1]['r2']:.4f}**，NRMSE **{pt[1]['nrmse_pct']:.2f}%**），"
        f"**MAE 相对持续法降低 {(1 - pt[1]['mae_kw'] / pt[0]['mae_kw']) * 100:.2f}%**。",
        "",
        "| 发现 | 实测证据 | 工程结论 |",
        "| --- | --- | --- |",
        f"| 未校准区间看似达标实则白天欠覆盖 | 总体 PICP = {r_raw['总体PICP_pct']:.3f}%，但白天 PICP 仅 **{r_raw['白天PICP_pct']:.3f}%**（距 90% 目标差 {r_raw['白天PICP绝对偏差_pp']:.3f} pp） | 评估光伏概率区间必须单独报告白天 PICP |",
        f"| 朴素全局 CQR 完全失效 | 校准 δ = **{raw['delta_cqr_naive_kw']:.4f} kW**（被夜间 `s=0` 原子质量钉住），白天 PICP 仍为 {r_ncqr['白天PICP_pct']:.3f}%，与未校准逐位相同 | 零膨胀场景下全局保形秩公式失效 |",
        f"| 朴素全局对称保形『凑数达标』但恶化白天精度 | 总体 PICP 凑到 {r_nsym['总体PICP_pct']:.3f}%（看似接近 90%），但白天 PICP 反跌至 **{r_nsym['白天PICP_pct']:.3f}%**，Winkler 从 {r_raw['Winkler区间得分_kW']:.3f} 恶化到 {r_nsym['Winkler区间得分_kW']:.3f} kW | 对称加宽只给中位数对称扩界，且受夜间零点挤压，反而牺牲白天覆盖 |",
        f"| **昼/夜分组 CQR（推荐默认）** | 白天 PICP 从 {r_raw['白天PICP_pct']:.3f}% 校准至 **{r_cqr['白天PICP_pct']:.3f}%**（绝对偏差 {r_raw['白天PICP绝对偏差_pp']:.3f} → **{r_cqr['白天PICP绝对偏差_pp']:.3f} pp**），且 **Winkler 区间得分 {r_cqr['Winkler区间得分_kW']:.3f} kW 为 6 种方法最低**（优于未校准 {r_raw['Winkler区间得分_kW']:.3f} kW） | CQR 非对称自适应修正（δ = "
        + f"{raw['delta_cqr_kw']:.3f}"
        + " kW）既提覆盖又不盲目加宽 |",
        "",
        "![概率区间方法覆盖率与区间带对比](docs/images/05_conformal_interval_coverage.png)",
        "",
        "六种区间方法完整对比表（名义目标覆盖率 90%）：",
        "",
        _md_table(
            it,
            [
                "区间方法",
                "总体PICP_pct",
                "白天PICP_pct",
                "白天PICP绝对偏差_pp",
                "夜间PICP_pct",
                "白天平均宽度_kW",
                "Winkler区间得分_kW",
            ],
            digits=3,
            rename={"白天平均宽度_kW": "白天宽度(kW)", "Winkler区间得分_kW": "Winkler得分(kW)"},
        ),
        "",
        "#### 条件覆盖消融（如实披露一个『更复杂但实测更差』的负结果）",
        "",
        "进一步在白天内部按 NWP 预报云量分为晴天（<25%）、多云（25%–70%）、阴天（>70%）三组独立校准 CQR（`δ_g` = "
        + ", ".join(f"{d:.3f}" for d in raw["delta_weather_cqr_kw"])
        + " kW）：",
        "",
        _md_table(
            bw,
            [
                "白天天气分组",
                "样本小时",
                "原始PICP_pct",
                "昼间CQR_PICP_pct",
                "天气分组CQR_PICP_pct",
                "昼间CQR宽度_kW",
                "天气分组CQR宽度_kW",
            ],
            digits=2,
        ),
        "",
        f"- **静态切分上**：天气细分组把多云白天 PICP 从 {bw[1]['昼间CQR_PICP_pct']:.2f}% 拉到 {bw[1]['天气分组CQR_PICP_pct']:.2f}%、阴天从 {bw[2]['昼间CQR_PICP_pct']:.2f}% 拉到 {bw[2]['天气分组CQR_PICP_pct']:.2f}%（更接近 90%），"
        f"但晴天过覆盖从 {bw[0]['昼间CQR_PICP_pct']:.2f}% 升至 {bw[0]['天气分组CQR_PICP_pct']:.2f}%，三组平均绝对偏差仅从 {raw['weather_group_abs_dev_mean_daylight_cqr_pp']:.2f} pp 微降至 {raw['weather_group_abs_dev_mean_weather_cqr_pp']:.2f} pp。",
        f"- **滚动回测上（跨时间泛化更关键）**：天气细分组首折白天 PICP 跌至 **{wf[0]['天气分组CQR白天PICP_pct']:.2f}%**（低于 90%），"
        f"3 折平均 {ws['wc_day_picp_mean_pct']:.2f}%；而简单稳健的**昼/夜两组 CQR** 3 折白天 PICP 范围为 "
        f"**[{ws['day_picp_min_pct']:.2f}%, {ws['day_picp_max_pct']:.2f}%]**，均值 **{ws['day_picp_mean_pct']:.2f}%**，"
        f"且滚动平均 Winkler 得分（{ws['cqr_winkler_mean_kw']:.3f} kW）优于原始区间（{ws['raw_winkler_mean_kw']:.3f} kW）。",
        "- **工程决策**：在样本量仅约千级白天校准小时、且气象漂移显著的日前场景中，**不盲目堆叠更细子组**（子组样本变少导致分位数方差增大、跨季不稳），"
        "因此仓库默认采用**昼/夜两组 Mondrian CQR**，把天气三组作为可复现的条件校准消融实验保留并公开其劣化证据。",
        "",
        "### 3. 扩展窗滚动起点回测（3 折，零泄漏）与爬坡事件预警",
        "",
        _md_table(
            wf,
            [
                "折次",
                "测试区间",
                "拟合小时",
                "校准小时",
                "测试小时",
                "P50_MAE_kW",
                "MAE技巧评分_pct",
                "原始白天PICP_pct",
                "CQR白天PICP_pct",
                "天气分组CQR白天PICP_pct",
            ],
            digits=3,
        ),
        "",
        f"- 滚动汇总：平均 MAE **{ws['mae_mean_kw']:.4f} kW**（标准差 {ws['mae_std_kw']:.4f} kW），平均 MAE 技巧评分 **+{ws['skill_mean_pct']:.2f}%**（最低单折仍 +{ws['skill_min_pct']:.2f}%）。",
        "",
        f"**爬坡幅值与事件预警**（阈值 `ΔP > 0.20 × P_cap = {rp[0]['爬坡阈值_kW']:.2f} kW/h`，真实测试集共发生 **{rp[0]['真实爬坡事件数']}** 次显著爬坡事件）：",
        "",
        _md_table(
            rp,
            [
                "模型",
                "爬坡幅值MAE_kW每h",
                "真实爬坡事件数",
                "预警事件数",
                "事件Precision",
                "事件Recall",
                "事件F1",
                "上行Recall",
                "下行Recall",
            ],
            digits=4,
        ),
        "",
        f"- **解读**：P50 模型的**幅值预测 MAE 从 {rp[0]['爬坡幅值MAE_kW每h']:.4f} 降到 {rp[1]['爬坡幅值MAE_kW每h']:.4f} kW/h（降低 {(1 - rp[1]['爬坡幅值MAE_kW每h'] / rp[0]['爬坡幅值MAE_kW每h']) * 100:.2f}%）**，"
        f"事件 Precision 从 {rp[0]['事件Precision']:.4f} 升至 **{rp[1]['事件Precision']:.4f}**、F1 从 {rp[0]['事件F1']:.4f} 升至 **{rp[1]['事件F1']:.4f}**，"
        f"但总 Recall 为 {rp[1]['事件Recall']:.4f}（与持续法 {rp[0]['事件Recall']:.4f} 相当）——说明 HGB 输出更平滑、减少了虚警（少报但报得更准），"
        f"对需要高 Recall 电网备用容量场景，应结合概率分位数（如 P90 上行分位触发预警）而非仅用 P50，这也是后续工作方向之一（不隐瞒当前阈值型 Recall 短板）。",
        "",
        "![滚动回测稳定性与爬坡预警指标对比](docs/images/06_ramp_and_walkforward.png)",
        "",
        "### 4. 复算命令、数据来源与边界",
        "",
        "```bash",
        "python scripts/export_advanced_benchmark.py          # 重算并导出 PNG / JSON(advanced) / README 本节",
        "python scripts/export_advanced_benchmark.py --check  # 离线秒级一致性核验",
        "python examples/run_probabilistic_demo.py             # 示例脚本：打印指标并导出 CSV 到 examples/output/",
        "```",
        "",
        "**数据来源与边界（重要）**：",
        "1. 输入特征 NWP 为 Open-Meteo JMA GSM **提前 24 小时预报快照**（CC BY 4.0），目标功率为 **ERA5 再分析气象驱动物理链模型生成的参考功率**，"
        "**不是真实光伏电站 SCADA 实测出力**，因此也不包含组件积灰、逆变器故障、限电弃光等非气象扰动，预测精度会高于真实电站现场水平（对外说明时须如实披露）。",
        "2. 保形校准的有限样本覆盖保证依赖校准样本与未来样本的**交换性（exchangeability）**。光伏时间序列具有自相关与季节漂移，严格意义上不满足完全交换性，"
        "因此本仓库同时给出 2024 独立测试与 3 折滚动起点回测的经验覆盖率范围，而不宣称数学上无条件保证 90.000% 覆盖。",
        "3. 非交叉后处理（排序单调化）会把预测分位数重新排序，满足 `q05 <= q50 <= q95`；所有区间再截断到物理边界 `[0, P_cap]`。",
    ]
    return "\n".join(lines)


def _plot_figures(res: dict) -> list[str]:
    """Render 2 Chinese-labelled PNG figures for probabilistic & conformal evaluation."""
    import matplotlib.pyplot as plt
    import numpy as np

    from pv_forecast.reporting import setup_cjk_font

    setup_cjk_font()
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    it = res["interval_table"].to_dict(orient="records")
    nc = res["nominal_coverage"] * 100.0

    # Figure 05: coverage bars by group + 7-day interval band illustration
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), gridspec_kw={"width_ratios": [1.2, 1.35]})
    short_labels = [
        "未校准\n原始",
        "朴素CQR\n(混夜间)",
        "朴素对称\n(混夜间)",
        "昼夜对称\nSplit",
        "昼夜CQR\n(推荐)",
        "昼内天气\nCQR消融",
    ]
    x = np.arange(len(it))
    w = 0.26
    ax1.bar(x - w, [r["总体PICP_pct"] for r in it], width=w, label="总体 PICP", color="#9E9E9E")
    ax1.bar(x, [r["白天PICP_pct"] for r in it], width=w, label="白天 PICP（核心）", color="#1F77B4")
    ax1.bar(x + w, [r["夜间PICP_pct"] for r in it], width=w, label="夜间 PICP", color="#2CA02C", alpha=0.8)
    ax1.axhline(nc, color="red", linestyle="--", linewidth=1.4, label=f"名义目标 {nc:.0f}%")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=8)
    ax1.set_ylim(50, 105)
    ax1.set_ylabel("经验覆盖率 PICP（%）")
    ax1.set_title("6 种区间方法：总体/白天/夜间覆盖率对比")
    ax1.legend(fontsize=7.5, loc="lower right", ncol=2)
    ax1.grid(axis="y", alpha=0.25)

    det = res["test_detail"]
    # Pick a clean 7-day window starting on day 45 of test set (full daylight + variability)
    start_day = min(45, max(0, len(det) // 24 - 7))
    sub = det.iloc[start_day * 24 : (start_day + 7) * 24]
    tx = np.arange(len(sub))
    ax2.fill_between(
        tx, sub["raw_lo_kw"], sub["raw_hi_kw"], color="#9E9E9E", alpha=0.30, label="未校准 90% 区间"
    )
    ax2.fill_between(
        tx, sub["cqr_lo_kw"], sub["cqr_hi_kw"], color="#1F77B4", alpha=0.22, label="昼/夜分组 CQR 区间"
    )
    ax2.plot(tx, sub["y_true_kw"], color="#D62728", linewidth=1.5, label="真实参考功率")
    ax2.plot(tx, sub["p50_kw"], color="#1F77B4", linestyle="--", linewidth=1.1, label="P50 点预测")
    ax2.set_xlabel("测试集连续 7 天小时序号")
    ax2.set_ylabel("交流功率（kW）")
    ax2.set_title(f"7 天连续区间带：白天 CQR 修正 δ = {res['delta_cqr_kw']:.2f} kW（夜间锁 0）")
    ax2.legend(fontsize=8, loc="upper left")
    ax2.grid(alpha=0.25)
    fig.suptitle(
        "光伏概率预测与保形校准实测：警惕『总体覆盖率达标、白天覆盖率失守』（目标功率为物理模型参考值）",
        fontsize=11.5,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    fig.text(
        0.01,
        0.005,
        "NWP：Open-Meteo JMA GSM 提前 24h 预报（CC BY 4.0）；参考功率：ERA5 驱动物理链模型（非电站 SCADA）。测试集：2024 全年独立时段。",
        fontsize=8,
        color="#555555",
    )
    fig.savefig(IMAGE_DIR / FIG_FILES[0], dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 06: walk-forward MAE skill & daytime PICP + ramp amplitude/P-R-F1 comparison
    wf = res["walk_forward"]
    rp = res["ramp_table"].to_dict(orient="records")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.6))
    folds = [f"第 {int(r['折次'])} 折" for _, r in wf.iterrows()]
    xf = np.arange(len(wf))
    ax1.bar(xf - 0.2, wf["MAE技巧评分_pct"], width=0.38, color="#4C78A8", label="MAE 技巧评分（%）")
    ax1.set_ylabel("MAE 技巧评分（%，相对 24h 持续法）")
    ax1.set_ylim(0, 60)
    ax1b = ax1.twinx()
    ax1b.plot(
        xf,
        wf["CQR白天PICP_pct"],
        color="#E45756",
        marker="o",
        linewidth=2.2,
        label="昼/夜分组 CQR 白天 PICP（%）",
    )
    ax1b.plot(
        xf,
        wf["天气分组CQR白天PICP_pct"],
        color="#F58518",
        marker="s",
        linestyle="--",
        linewidth=1.5,
        label="昼内天气组 CQR 白天 PICP（%）",
    )
    ax1b.axhline(90.0, color="red", linestyle=":", linewidth=1.2)
    ax1b.set_ylabel("滚动测试集白天 PICP（%）")
    ax1b.set_ylim(70, 100)
    ax1.set_xticks(xf)
    ax1.set_xticklabels(folds)
    ax1.set_title("扩展窗 3 折滚动回测：技巧评分稳定、覆盖无泄漏")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="lower right")

    r0 = rp[0]
    r1 = rp[1]
    # Scale MAE separately in text, plot normalized/grouped P/R/F1 and annotate MAE above
    xx = np.arange(3)
    vals0 = [r0["事件Precision"], r0["事件Recall"], r0["事件F1"]]
    vals1 = [r1["事件Precision"], r1["事件Recall"], r1["事件F1"]]
    ax2.bar(xx - 0.18, vals0, width=0.34, color="#9E9E9E", label="24h 持续法")
    ax2.bar(xx + 0.18, vals1, width=0.34, color="#2CA02C", label="白天 HGB-P50")
    ax2.set_xticks(xx)
    ax2.set_xticklabels(["事件 Precision", "事件 Recall", "事件 F1"])
    ax2.set_ylim(0, 0.8)
    ax2.set_ylabel("事件分类指标（0–1）")
    ax2.set_title(
        f"光伏爬坡预警（阈值 {r0['爬坡阈值_kW']:.1f} kW/h）\n幅值 MAE：{r0['爬坡幅值MAE_kW每h']:.3f} → {r1['爬坡幅值MAE_kW每h']:.3f} kW/h"
    )
    for i in range(3):
        ax2.text(xx[i] - 0.18, vals0[i] + 0.015, f"{vals0[i]:.2f}", ha="center", fontsize=8)
        ax2.text(xx[i] + 0.18, vals1[i] + 0.015, f"{vals1[i]:.2f}", ha="center", fontsize=8)
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("时间序列滚动回测稳健性与光伏功率爬坡预警能力（真实运行输出）", fontsize=12)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.text(
        0.01,
        0.005,
        "滚动回测每折严格满足 拟合样本时间 < 保形校准样本时间 < 测试样本时间。爬坡 Recall 短板已在正文如实披露。",
        fontsize=8,
        color="#555555",
    )
    fig.savefig(IMAGE_DIR / FIG_FILES[1], dpi=150, bbox_inches="tight")
    plt.close(fig)
    return list(FIG_FILES)


def export() -> None:
    """Recompute probabilistic benchmarks live and write PNGs + JSON advanced key + README block."""
    from pv_forecast.config import FEATURE_MODE_NWP, ModelParams, PhysicsParams
    from pv_forecast.data import load_nwp_forecast, load_public_weather, prepare_forecast_dataset
    from pv_forecast.probabilistic import run_probabilistic_benchmark

    phys, params = PhysicsParams(), ModelParams()
    nwp_df, _ = load_nwp_forecast(verify_hash=True)
    era5_df, _ = load_public_weather(verify_hash=True)
    ds = prepare_forecast_dataset(nwp_df, phys, obs_weather=era5_df)

    res = run_probabilistic_benchmark(
        ds,
        phys,
        params,
        feature_mode=FEATURE_MODE_NWP,
        nominal_coverage=0.90,
        ramp_threshold_pct=0.20,
        walk_splits=3,
        train_ratio=0.8,
    )
    raw_keys = [
        "nominal_coverage",
        "delta_cqr_naive_kw",
        "delta_sym_naive_kw",
        "delta_cqr_kw",
        "delta_sym_kw",
        "delta_weather_cqr_kw",
        "weather_group_abs_dev_mean_raw_pp",
        "weather_group_abs_dev_mean_daylight_cqr_pp",
        "weather_group_abs_dev_mean_weather_cqr_pp",
        "daytime_share_test_pct",
        "walk_forward_summary",
    ]
    raw = {k: res[k] for k in raw_keys}
    for k in ("interval_table", "by_weather_coverage", "point_table", "ramp_table", "walk_forward"):
        raw[k] = _to_native(res[k])

    pngs = _plot_figures(res)
    section_md = _render_section_md(raw)
    r_raw, _, r_nsym, _, r_cqr, _ = raw["interval_table"]
    pt = raw["point_table"]
    check_strings = [
        f"{pt[1]['mae_kw']:.4f} kW",
        f"{r_raw['白天PICP_pct']:.3f}%",
        f"{r_nsym['白天PICP_pct']:.3f}%",
        f"{r_cqr['白天PICP_pct']:.3f}%",
        f"{r_cqr['Winkler区间得分_kW']:.3f} kW",
        f"{raw['walk_forward_summary']['day_picp_mean_pct']:.2f}%",
        *(f"docs/images/{p}" for p in pngs),
    ]

    doc = json.loads(BENCHMARK_JSON.read_text(encoding="utf-8"))
    doc["advanced"] = {
        "provenance": "NWP: Open-Meteo JMA GSM 24h-ahead forecast (CC BY 4.0); target: ERA5-driven physics reference power (not plant SCADA)",
        "params": {
            "feature_mode": FEATURE_MODE_NWP,
            "nominal_coverage": 0.90,
            "ramp_threshold_pct": 0.20,
            "walk_splits": 3,
            "train_ratio": 0.8,
        },
        "raw": _to_native(raw),
        "formatted": {
            "p50_mae_kw": f"{pt[1]['mae_kw']:.4f}",
            "raw_day_picp": f"{r_raw['白天PICP_pct']:.3f}",
            "cqr_day_picp": f"{r_cqr['白天PICP_pct']:.3f}",
            "cqr_winkler": f"{r_cqr['Winkler区间得分_kW']:.3f}",
            "wf_skill_mean": f"{raw['walk_forward_summary']['skill_mean_pct']:.2f}",
        },
        "check_strings": check_strings,
        "png_files": pngs,
        "section_md": section_md,
    }
    BENCHMARK_JSON.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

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
        "[OK] 深度分析 概率预测与保形校准基准已导出并校验通过：2 张 PNG + JSON advanced 键 + README 高级章节。"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="仅离线核验 JSON/README/PNG 一致性（纯标准库秒级）"
    )
    args = parser.parse_args(argv)
    if args.check:
        problems = check_existing()
        if problems:
            for p in problems:
                print("[FAIL]", p)
            return 1
        print("[OK] advanced benchmark JSON / README / PNG / 数学恒等式核验一致。")
        return 0
    export()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
