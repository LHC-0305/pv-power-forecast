"""Pure-Python reporting utilities: PNG setup, CSV/Excel export and offline HTML report.

Never imports streamlit. Safe to call from scripts, examples, tests and UI alike.
"""

from __future__ import annotations

import base64
import html
import io
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache

import matplotlib

matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from openpyxl.styles import Font  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402

CSV_FORMULA_PREFIXES = ("=", "+", "-", "@")
CJK_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "Source Han Sans SC",
    "WenQuanYi Micro Hei",
    "PingFang SC",
]


@lru_cache(maxsize=1)
def _find_cjk_font_name() -> str:
    """Search installed fonts once for an available CJK font (cached lookup only)."""
    for name in CJK_FONT_CANDIDATES:
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "DejaVu Sans"


def setup_cjk_font() -> str:
    """Configure matplotlib for Chinese labels and minus signs; return chosen font name."""
    chosen = _find_cjk_font_name()
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    return chosen


def _escape_formula_cell(value):
    """Prefix spreadsheet formula trigger strings with apostrophe (text columns only)."""
    if isinstance(value, str) and value.lstrip().startswith(CSV_FORMULA_PREFIXES):
        return "'" + value
    return value


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 with BOM CSV with formula-injection protection."""
    safe = df.copy()
    for col in safe.columns:
        dtype = safe[col].dtype
        if isinstance(dtype, pd.StringDtype) or pd.api.types.is_object_dtype(dtype):
            safe[col] = safe[col].map(_escape_formula_cell)
    return safe.to_csv(index=False).encode("utf-8-sig")


def _safe_sheet_name(raw: str, used: set[str]) -> str:
    clean = re.sub(r"[\[\]:*?/\\]", "_", str(raw)).strip() or "Sheet"
    clean = clean[:31]
    base = clean
    idx = 2
    while clean in used:
        suffix = f"_{idx}"
        clean = base[: 31 - len(suffix)] + suffix
        idx += 1
    used.add(clean)
    return clean


def to_excel_bytes(sheets: Mapping[str, pd.DataFrame]) -> bytes:
    """Write multiple DataFrames into an .xlsx workbook (openpyxl), with header styling."""
    if not sheets:
        raise ValueError("Excel 导出至少需要一个工作表。")
    buf = io.BytesIO()
    used: set[str] = set()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, df in sheets.items():
            if not isinstance(df, pd.DataFrame):
                raise TypeError(f"工作表 {name} 不是 pandas DataFrame。")
            df = df.copy()
            for col in df.columns:
                if isinstance(df[col].dtype, pd.StringDtype) or pd.api.types.is_object_dtype(df[col].dtype):
                    df[col] = df[col].map(_escape_formula_cell)
            sheet_name = _safe_sheet_name(name, used)
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = Font(bold=True)
            for col_idx in range(1, len(df.columns) + 1):
                series_vals = df.iloc[:, col_idx - 1].head(500).tolist()
                max_len = max(
                    [len(str(df.columns[col_idx - 1]))]
                    + [len(str(v)) if v is not None else 0 for v in series_vals]
                )
                ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, 10), 42)
    return buf.getvalue()


def figure_to_base64_png(fig: Figure, dpi: int = 130) -> str:
    """Render matplotlib Figure to base64 PNG string without mutating external state."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def _fmt_cell(v) -> str:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return "—"
    if isinstance(v, (float,)):
        av = abs(v)
        if av == 0:
            return "0"
        if av >= 1000 or av < 0.01:
            return f"{v:,.4g}" if av < 0.01 else f"{v:,.2f}"
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return html.escape(str(v))


def html_report_bytes(
    title: str,
    subtitle: str,
    kpis: Sequence[tuple[str, str]],
    figures: Sequence[tuple[str, Figure]],
    tables: Sequence[tuple[str, pd.DataFrame]],
    notes: Sequence[str],
) -> bytes:
    """Build a self-contained, offline, printable HTML report (no external JS/CSS).

    All text strings are HTML-escaped (XSS safe). Figures are embedded as base64 PNG.
    Deterministic for identical inputs (no wall-clock timestamp injected).
    """
    parts = [
        "<!DOCTYPE html>",
        '<html lang="zh-CN"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{html.escape(title)}</title>",
        """<style>
body { font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; color: #222; margin: 28px auto; max-width: 1080px; line-height: 1.55; padding: 0 16px; }
h1 { font-size: 24px; margin-bottom: 4px; }
.sub { color: #555; font-size: 14px; margin-bottom: 20px; }
.kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin: 16px 0 24px; }
.card { border: 1px solid #dde3ea; border-left: 4px solid #1E88E5; border-radius: 6px; padding: 10px 14px; background: #fafcff; }
.card .k { font-size: 12px; color: #566; }
.card .v { font-size: 20px; font-weight: 700; margin-top: 4px; }
h2 { font-size: 18px; border-bottom: 2px solid #1E88E5; padding-bottom: 4px; margin-top: 28px; }
table { border-collapse: collapse; width: 100%; font-size: 12px; margin: 10px 0 18px; }
th, td { border: 1px solid #e2e8f0; padding: 5px 7px; text-align: right; }
th { background: #f1f5f9; font-weight: 600; }
td:first-child, th:first-child { text-align: left; }
img { max-width: 100%; height: auto; display: block; margin: 8px auto; }
.figcap { text-align: center; color: #555; font-size: 12px; margin-bottom: 12px; }
ul { font-size: 13px; }
@media print { body { margin: 0; } .card { break-inside: avoid; } h2 { page-break-after: avoid; } }
</style></head><body>""",
        f"<h1>{html.escape(title)}</h1>",
        f'<div class="sub">{html.escape(subtitle)}</div>',
        '<div class="kpis">',
    ]
    for label, value in kpis:
        parts.append(
            f'<div class="card"><div class="k">{html.escape(str(label))}</div>'
            f'<div class="v">{html.escape(str(value))}</div></div>'
        )
    parts.append("</div>")

    if figures:
        parts.append("<h2>分析图表</h2>")
    for caption, fig in figures:
        b64 = figure_to_base64_png(fig)
        parts.append(f'<img alt="{html.escape(caption)}" src="data:image/png;base64,{b64}">')
        parts.append(f'<div class="figcap">{html.escape(caption)}</div>')

    for table_title, df in tables:
        parts.append(f"<h2>{html.escape(table_title)}</h2>")
        headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
        rows_html = []
        for _, row in df.iterrows():
            cells = "".join(f"<td>{_fmt_cell(v)}</td>" for v in row.tolist())
            rows_html.append(f"<tr>{cells}</tr>")
        parts.append(f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows_html)}</tbody></table>")

    if notes:
        parts.append("<h2>口径、公式与边界声明</h2><ul>")
        for note in notes:
            parts.append(f"<li>{html.escape(str(note))}</li>")
        parts.append("</ul>")

    parts.append("</body></html>")
    return "".join(parts).encode("utf-8")
