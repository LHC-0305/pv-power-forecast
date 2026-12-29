"""cdf_vector P2 分位数 CDF 与 E|X| 生存函数积分向量化基准（bit-exact 一致性核验）。"""

from __future__ import annotations  # noqa: E402

import argparse
import json
import os
import platform
import statistics
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

JSON_PATH = ROOT / "docs" / "cdf_vector_benchmark_results.json"
PNG_PATH = ROOT / "docs" / "images" / "cdf_vector_performance.png"
README_PATH = ROOT / "README.md"
START_MARK = "<!-- CDF_VECTOR_BENCHMARK_SECTION_START -->"
END_MARK = "<!-- CDF_VECTOR_BENCHMARK_SECTION_END -->"


def _clean(obj: Any) -> Any:
    """递归转换 numpy/pandas 标量与数组为原生 JSON 类型。"""
    import numpy as np
    import pandas as pd

    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return _clean(obj.to_dict(orient="records"))
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def _pick_cjk_font() -> str:
    """选择可用中文字体名用于 matplotlib 局部 rc_context。"""
    from matplotlib import font_manager

    candidates = [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Noto Sans CJK TC",
        "Source Han Sans SC",
        "WenQuanYi Micro Hei",
        "SimHei",
        "PingFang SC",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            return name
    return "DejaVu Sans"


def _env_info() -> dict[str, Any]:
    """采集基准实测环境信息（核数、版本、线程设置与时间点），保证数字可审计。"""
    import numpy as np

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "numpy": np.__version__,
        "measured_at": __import__("datetime").datetime.now().astimezone().isoformat(timespec="seconds"),
        "thread_env": {
            k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
        },
    }
    try:
        import numba

        info["numba"] = numba.__version__
    except ImportError:
        info["numba"] = None
    return info


def _time_repeats(fn, repeats: int = 3) -> list[float]:
    """重复计时 repeats 次返回每次墙钟秒数列表（调用方先 warmup）。"""
    import time

    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t0)
    return out


def _median(xs: list[float]) -> float:
    """返回列表中位数。"""
    return float(statistics.median(xs))


def _upsert_readme(text: str, block: str) -> str:
    """幂等替换或追加 README 中的 cdf_vector 基准区块（保持 LF 换行）。"""
    text = text.replace("\r\n", "\n")
    if START_MARK in text and END_MARK in text:
        i = text.index(START_MARK)
        j = text.index(END_MARK) + len(END_MARK)
        return text[:i] + block + text[j:]
    return text.rstrip() + "\n\n" + block + "\n"


def _write_json_png_readme(res: dict[str, Any], render_png_fn, render_section_fn) -> None:
    """写出 JSON、中文 PNG 与 README 对应区块（统一 LF）。"""
    import matplotlib

    matplotlib.use("Agg")
    res = _clean(res)
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(
        json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    render_png_fn(res)
    README_PATH.write_text(
        _upsert_readme(README_PATH.read_text(encoding="utf-8"), render_section_fn(res)),
        encoding="utf-8",
        newline="\n",
    )


def _check_common(render_section_fn) -> list[str]:
    """纯标准库离线核验公共部分：文件齐全、JSON 有限性、README 区块与重渲染一致、PNG 非空。"""
    errs: list[str] = []
    for p in (JSON_PATH, README_PATH, PNG_PATH):
        if not p.exists():
            errs.append(f"缺少文件：{p.relative_to(ROOT)}")
    if errs:
        return errs
    res = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    rm = README_PATH.read_text(encoding="utf-8")
    if START_MARK not in rm or END_MARK not in rm:
        errs.append("README 缺少 CDF_VECTOR_BENCHMARK 区块标记")
    else:
        i = rm.index(START_MARK)
        j = rm.index(END_MARK) + len(END_MARK)
        if rm[i:j] != render_section_fn(res):
            errs.append("README cdf_vector 基准区块与 JSON 重渲染结果不一致")
    if PNG_PATH.stat().st_size < 10_000:
        errs.append(f"PNG 文件过小（{PNG_PATH.stat().st_size} 字节）")
    return errs


_LEGACY_CDF_SRC = 'def quantile_cdf_values(\n    x_values: Sequence[float],\n    quantile_matrix_at_taus: np.ndarray,\n    taus: Sequence[float],\n    upper_bound: float,\n    lower_bound: float = 0.0,\n) -> np.ndarray:\n    """由有序分位水平 taus 上的预测矩阵逐行线性插值估计有界支撑 [lower, upper] 上的 CDF F_hat(x)。\n\n    功率 CDF 取 lower_bound=0, upper_bound=cap；带符号一阶差分（爬坡）ΔP 的物理支撑恰为\n    [-cap, +cap]（因 P_t ∈ [0, cap]），故爬坡 CDF 取 lower_bound=-cap, upper_bound=cap。\n    超出支撑区间的 x 由 np.interp 端点截断到 0 或 1，输出保证对 x 单调不减且位于 [0, 1]。\n    """\n    q_mat = np.asarray(quantile_matrix_at_taus, dtype=float)\n    xs = np.asarray(x_values, dtype=float)\n    t_arr = np.asarray(taus, dtype=float)\n    lo, hi = float(lower_bound), float(upper_bound)\n    n, m = q_mat.shape\n    if hi <= lo:\n        raise ValueError("upper_bound 必须大于 lower_bound。")\n    if xs.size != n or t_arr.size != m or m == 0:\n        raise ValueError("x_values 长度、分位矩阵行数与 taus 长度必须匹配且非空。")\n    if np.any(np.diff(t_arr) <= 0.0):\n        raise ValueError("taus 必须严格递增。")\n    nodes_y = np.concatenate(([0.0], t_arr, [1.0]))\n    q_clip = np.sort(np.clip(q_mat, lo, hi), axis=1)\n    out = np.empty(n, dtype=float)\n    for i in range(n):\n        nodes_x = np.maximum.accumulate(np.concatenate(([lo], q_clip[i], [hi])))\n        out[i] = np.interp(xs[i], nodes_x, nodes_y)\n    return np.clip(out, 0.0, 1.0)'
_LEGACY_EAD_SRC = 'def expected_abs_deviation_survival_integral(\n    quantile_matrix_at_taus: np.ndarray,\n    taus: Sequence[float],\n    lower_bound: float,\n    upper_bound: float,\n    n_grid: int = 2001,\n) -> np.ndarray:\n    """由带符号变量 CDF 用生存函数层蛋糕公式估计 E|X|：∫_0^{upper} [1-F(z)+F(-z)] dz。\n\n    仅当被积变量支撑含于 [lower_bound, upper_bound] 且 upper_bound > 0 时成立（对功率爬坡 ΔP，\n    支撑为 [-cap, +cap]，故 upper=cap 恰为最大可能绝对值）。返回非负数组，上限不超过 upper_bound。\n    """\n    lo, hi = float(lower_bound), float(upper_bound)\n    if lo >= 0.0 or hi <= 0.0:\n        raise ValueError("E|X| 积分要求支撑下界 lower_bound < 0 且上界 upper_bound > 0。")\n    n = quantile_matrix_at_taus.shape[0]\n    if n == 0:\n        return np.zeros(0, dtype=float)\n    zg = np.linspace(0.0, hi, int(n_grid))\n    surv = np.empty((n, zg.size), dtype=float)\n    surv[:, 0] = 1.0\n    surv[:, -1] = np.clip(\n        1.0\n        - quantile_cdf_values(np.full(n, hi), quantile_matrix_at_taus, taus, hi, lo)\n        + quantile_cdf_values(np.full(n, -hi), quantile_matrix_at_taus, taus, hi, lo),\n        0.0,\n        1.0,\n    )\n    for j in range(1, zg.size - 1):\n        z = zg[j]\n        f_hi = quantile_cdf_values(np.full(n, z), quantile_matrix_at_taus, taus, hi, lo)\n        f_lo = quantile_cdf_values(np.full(n, -z), quantile_matrix_at_taus, taus, hi, lo)\n        surv[:, j] = np.clip(1.0 - f_hi + f_lo, 0.0, 1.0)\n    dz = hi / (zg.size - 1)\n    weights = np.full(zg.size, dz)\n    weights[0] *= 0.5\n    weights[-1] *= 0.5\n    return np.clip(surv @ weights, 0.0, hi)'

from pv_forecast.quantile_ramp_pit import expected_abs_deviation_survival_integral, quantile_cdf_values  # noqa: E402


def _make_legacy_ead():
    """独立命名空间编译旧版两个函数，确保旧 E|X| 调用的也是旧 quantile_cdf_values。"""
    from collections.abc import Sequence

    ns = {"np": __import__("numpy"), "Sequence": Sequence}
    exec(_LEGACY_CDF_SRC, ns)
    exec(_LEGACY_EAD_SRC, ns)
    return ns["quantile_cdf_values"], ns["expected_abs_deviation_survival_integral"]


def _make_inputs():
    """构造 (300, 19) 分位矩阵与 [-cap, +cap] 支撑（合成演示分位数）。"""
    import numpy as np

    rng = np.random.default_rng(202604)
    taus = np.round(np.linspace(0.02, 0.98, 19), 4)
    cap = 100.0
    n = 300
    centers = rng.normal(0.0, 25.0, size=n)
    q_mat = np.empty((n, len(taus)), dtype=float)
    for j, t in enumerate(taus):
        from statistics import NormalDist

        z = NormalDist().inv_cdf(float(t))
        q_mat[:, j] = np.clip(centers + 18.0 * z + rng.normal(0, 1.5, size=n), -cap, cap)
    q_mat = np.sort(q_mat, axis=1)
    x_vals = rng.uniform(-1.2 * cap, 1.2 * cap, size=n)
    return q_mat, taus, cap, x_vals


def _run_bench() -> dict[str, Any]:
    """实测新旧 quantile_cdf_values 与 expected_abs_deviation_survival_integral 耗时及逐位差。"""
    import numpy as np

    q_mat, taus, cap, xs = _make_inputs()
    leg_cdf, leg_ead = _make_legacy_ead()
    # Warmup
    leg_cdf(xs, q_mat, taus, cap, -cap)
    quantile_cdf_values(xs, q_mat, taus, cap, -cap)
    expected_abs_deviation_survival_integral(q_mat, taus, -cap, cap, 2001)

    c_old_s = _time_repeats(lambda: leg_cdf(xs, q_mat, taus, cap, -cap), 3)
    c_new_s = _time_repeats(lambda: quantile_cdf_values(xs, q_mat, taus, cap, -cap), 3)
    c_old, c_new = leg_cdf(xs, q_mat, taus, cap, -cap), quantile_cdf_values(xs, q_mat, taus, cap, -cap)
    c_max_d = float(np.max(np.abs(c_old - c_new)))
    c_bit = bool(np.array_equal(c_old, c_new))

    e_old_s = _time_repeats(lambda: leg_ead(q_mat, taus, -cap, cap, 2001), 3)
    e_new_s = _time_repeats(lambda: expected_abs_deviation_survival_integral(q_mat, taus, -cap, cap, 2001), 3)
    e_old = leg_ead(q_mat, taus, -cap, cap, 2001)
    e_new = expected_abs_deviation_survival_integral(q_mat, taus, -cap, cap, 2001)
    e_max_d = float(np.max(np.abs(e_old - e_new)))
    e_bit = bool(np.array_equal(e_old, e_new))

    return {
        "data_label": "分位数矩阵由固定种子随机生成并单调排序（合成演示分位数，非真实电站预测）；计时与差异为实跑结果",
        "env": _env_info(),
        "shape": [int(q_mat.shape[0]), int(q_mat.shape[1])],
        "n_grid": 2001,
        "cdf": {
            "label": "quantile_cdf_values（300×19，n_grid 不适用）",
            "legacy_runs_s": c_old_s,
            "legacy_median_s": _median(c_old_s),
            "new_runs_s": c_new_s,
            "new_median_s": _median(c_new_s),
            "speedup": _median(c_old_s) / _median(c_new_s),
            "max_abs_diff": c_max_d,
            "bit_exact": c_bit,
        },
        "ead": {
            "label": "expected_abs_deviation_survival_integral（n_grid=2001）",
            "legacy_runs_s": e_old_s,
            "legacy_median_s": _median(e_old_s),
            "new_runs_s": e_new_s,
            "new_median_s": _median(e_new_s),
            "speedup": _median(e_old_s) / _median(e_new_s),
            "max_abs_diff": e_max_d,
            "bit_exact": e_bit,
        },
    }


def _render_section(res: dict[str, Any]) -> str:
    """渲染 P2 README cdf_vector 区块。"""
    c, e = res["cdf"], res["ead"]
    lines = [
        START_MARK,
        "## cdf_vector 性能实证：分位 CDF 与层蛋糕 E|X| 积分向量化（逐位无损）",
        "",
        f"> **口径声明**：{res['data_label']}。环境：{res['env']['logical_cpus']} 逻辑核、Python {res['env']['python']}、NumPy {res['env']['numpy']}，3 次重复取中位数（原始秒数存 `docs/cdf_vector_benchmark_results.json`）。",
        "",
        "| 函数与规模 | 旧逐点插值循环 (s) | 新批量插值 (s) | 实测提速 | 最大绝对差 | 逐位相等 |",
        "|---|---:|---:|---:|---:|---|",
        f"| {c['label']} | {c['legacy_median_s']:.4f} | {c['new_median_s']:.4f} | **{c['speedup']:.2f}×** | {c['max_abs_diff']:.1f} | {'是' if c['bit_exact'] else '否'} |",
        f"| {e['label']} | {e['legacy_median_s']:.4f} | {e['new_median_s']:.4f} | **{e['speedup']:.1f}×** | {e['max_abs_diff']:.1f} | {'是' if e['bit_exact'] else '否'} |",
        "",
        "- **为什么能提速上百倍且数字逐位不变**：旧 `E|X|` 对 2001 个积分网格点每个点都调用两次 `quantile_cdf_values`，"
        "每次内部又对 300 行逐行拼接节点并调用 1 次 `np.interp`（合计约 1.2 百万次 Python 层 `np.interp` 调用）。"
        "新版预先把每行 `[lo, sorted(q), hi]` 节点矩阵算一次，每行只调用 **1 次** `np.interp` 批量插值整个查询向量（`[z_grid, -z_grid]` 拼接），"
        "插值点的数学位置与舍入完全不变，因此结果与旧参考逐位（bit-exact）相等。",
        "",
        "![cdf_vector 向量化性能基准](docs/images/cdf_vector_performance.png)",
        "",
        "```bash",
        "python scripts/export_cdf_vector_benchmark.py",
        "python scripts/export_cdf_vector_benchmark.py --check",
        "```",
        END_MARK,
    ]
    return "\n".join(lines)


def _render_png(res: dict[str, Any]) -> None:
    """绘制中文双面板图：E|X| 积分加速比与 CDF/积分精度对比（对数轴展示数量级）。"""
    import matplotlib
    import matplotlib.pyplot as plt
    import numpy as np

    font = _pick_cjk_font()
    c, e = res["cdf"], res["ead"]
    with matplotlib.rc_context(
        {
            "font.sans-serif": [font, "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.dpi": 130,
        }
    ):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
        items = ["分位 CDF\n(300×19)", "E|X| 层蛋糕积分\n(n_grid=2001)"]
        old_v = [c["legacy_median_s"], e["legacy_median_s"]]
        new_v = [c["new_median_s"], e["new_median_s"]]
        x = np.arange(2)
        w = 0.32
        b1 = ax1.bar(x - w / 2, old_v, w, color="#94A3B8", label="旧逐点 Python 循环")
        b2 = ax1.bar(x + w / 2, new_v, w, color="#2563EB", label="新向量化插值")
        ax1.set_yscale("log")
        from matplotlib.ticker import FuncFormatter  # noqa: PLC0415

        ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
        for bars in (b1, b2):
            for bar in bars:
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.15,
                    f"{bar.get_height():.4f}s",
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                )
        ax1.set_xticks(x, items)
        ax1.set_ylabel("耗时中位数（秒，对数轴）")
        ax1.set_title("左：对数轴耗时对比（越低越好）", fontsize=11)
        ax1.grid(axis="y", alpha=0.25)
        ax1.legend(fontsize=9)

        sp = [c["speedup"], e["speedup"]]
        bars = ax2.bar(items, sp, color="#16A34A", width=0.45)
        for bar, s in zip(bars, sp, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                s + max(sp) * 0.03,
                f"{s:.1f}×",
                ha="center",
                va="bottom",
                fontsize=12,
                fontweight="bold",
            )
        ax2.set_ylim(0, max(sp) * 1.25)
        ax2.set_ylabel("实测加速比（倍）")
        ax2.set_title(
            f"右：加速比与最大绝对差（两者均为 {c['max_abs_diff'] + e['max_abs_diff']:.1f}）", fontsize=11
        )
        ax2.grid(axis="y", alpha=0.25)
        fig.suptitle("P2 分位数与生存函数积分向量化（合成演示分位数，实测 bit-exact）", fontsize=12)
        fig.tight_layout()
        PNG_PATH.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(PNG_PATH, dpi=130, bbox_inches="tight")
        plt.close(fig)


def check_only() -> list[str]:
    """纯标准库离线一致性检查。"""
    errs = _check_common(_render_section)
    if errs:
        return errs
    res = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    for key in ("cdf", "ead"):
        d = res[key]
        if abs(d["legacy_median_s"] / d["new_median_s"] - d["speedup"]) > 1e-9:
            errs.append(f"{key} 加速比不自洽")
        if not d["bit_exact"] or d["max_abs_diff"] != 0.0:
            errs.append(f"{key} 非逐位一致")
    return errs


def main() -> int:
    """CLI 入口。"""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        errs = check_only()
        for e in errs:
            print("[FAIL]", e)
        if not errs:
            print("[OK] cdf_vector 基准 JSON / README / PNG 离线一致性通过。")
        return 1 if errs else 0
    res = _clean(_run_bench())
    _write_json_png_readme(res, _render_png, _render_section)
    errs = check_only()
    for e in errs:
        print("[FAIL]", e)
    if not errs:
        print(
            "[OK] cdf_vector 基准已写出：加速比 CDF=",
            round(res["cdf"]["speedup"], 2),
            "EAD=",
            round(res["ead"]["speedup"], 2),
        )
    return 1 if errs else 0


if __name__ == "__main__":
    raise SystemExit(main())
