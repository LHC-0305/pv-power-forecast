"""数据来源表离线核验与 README 同源渲染脚本。

本文件 schema、元数据与 README 渲染使用 Python 标准库离线可运行；仓内数值对账扩展（`repo_extra_checks`）会导入仓内 `pv_forecast` 包及其运行依赖（含 scikit-learn 等 requirements 依赖），需在安装依赖的环境中执行 `--check`：
    python3 scripts/verify_data_sources.py --check            # 离线校验 schema、常量对账与 README 一致性
    python3 scripts/verify_data_sources.py --update-readme     # 幂等回写 README 来源表标记块
    python3 scripts/verify_data_sources.py --online           # 可选人工联网探测来源页 HTTP 状态（不写文件）
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from datetime import date as _date
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "docs" / "data_sources.json"
README_PATH = ROOT / "README.md"
BEGIN = "<!-- BEGIN:DATA_SOURCE_TABLE -->"
END = "<!-- END:DATA_SOURCE_TABLE -->"

REQUIRED_FIELDS = (
    "id",
    "name",
    "metric_or_scope",
    "value",
    "unit",
    "source_org",
    "url",
    "version_or_date",
    "license",
    "download_method",
    "verification_status",
    "used_in_model",
    "is_point_in_time",
    "evidence_note",
)
VALID_STATUS = {"已复核", "演示参数", "待核验"}
DATE_RE = re.compile(r"20\d{2}-\d{2}-\d{2}")


def load_data() -> dict:
    """读取本仓唯一来源表 JSON 文件。"""
    return json.loads(DATA_PATH.read_text(encoding="utf-8"))


def _escape_cell(text: object) -> str:
    """转义 Markdown 表格单元格中的竖线与换行，避免破列。"""
    s = str(text)
    return s.replace("|", "\\|").replace("\n", " ")


def render_full_block(data: dict) -> str:
    """根据来源 JSON 渲染 README 自动来源表标记块（保证表格数字与 JSON 唯一源一致）。"""
    lines = [
        BEGIN,
        "<!-- 本表由 scripts/verify_data_sources.py 根据 docs/data_sources.json 自动生成，请勿手改。 -->",
        f"> **数据口径与演示占比说明**：{data['demo_data_notice']}",
        (
            "> **核验状态说明**：`已复核` 表示于 "
            f"{data['verified_on']} 在线打开官方来源页核对过原文文号、数值或许可条款；"
            "`演示参数` 表示模型人为设定的演示假设（非外部实测事实）；"
            "`待核验` 表示外部线索尚未核到官方原页原文，强制不进入基准模型。"
        ),
        "",
        "| 名称 | 指标 / 口径与数值 | 版本 / 时点 | 许可与使用限制 | 核验状态 | 进基准模型 | 来源链接 | 下载方式 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for item in data["sources"]:
        if item["value"] is not None and str(item["value"]).strip():
            val_unit = str(item["value"])
            if item["unit"] and str(item["unit"]) not in val_unit:
                val_unit = f"{val_unit} {item['unit']}".strip()
            scope = f"{item['metric_or_scope']}（{val_unit}）"
        else:
            scope = item["metric_or_scope"]
        used = "是" if item["used_in_model"] else "否"
        link = f"[原页]({item['url']})"
        row = [
            item["name"],
            scope,
            item["version_or_date"],
            item["license"],
            item["verification_status"],
            used,
            link,
            item["download_method"],
        ]
        lines.append("| " + " | ".join(_escape_cell(c) for c in row) + " |")
    return "\n".join(lines) + "\n" + END


def validate_data(data: dict) -> tuple[int, int, int]:
    assert isinstance(data.get("slug"), str) and data["slug"].strip(), "slug 缺失"
    vo = str(data.get("verified_on", ""))
    assert DATE_RE.fullmatch(vo), f"verified_on 须为 YYYY-MM-DD 日期格式，实际为 {vo!r}"
    vo_date = _date.fromisoformat(vo)
    assert vo_date <= _date.today(), f"verified_on 不得晚于当前日期: {vo}"
    assert isinstance(data.get("sources"), list) and data["sources"], "sources 必须非空"
    ids = set()
    n_ver = n_demo = n_pend = 0
    for item in data["sources"]:
        assert isinstance(item, dict)
        for field in REQUIRED_FIELDS:
            assert field in item, f"来源 {item.get('id', '?')} 缺少字段 {field}"
        sid = item["id"]
        assert sid not in ids, f"重复的来源 id: {sid}"
        ids.add(sid)
        st = item["verification_status"]
        assert st in VALID_STATUS, f"非法核验状态 {st}"
        assert isinstance(item["used_in_model"], bool), f"{sid} used_in_model 必须是布尔值"
        assert isinstance(item["is_point_in_time"], bool), f"{sid} is_point_in_time 必须是布尔值"
        if st == "待核验":
            n_pend += 1
            assert item["used_in_model"] is False, f"待核验来源 {sid} 严禁进入基准模型"
        elif st == "演示参数":
            n_demo += 1
            blob = str(item["license"]) + str(item["evidence_note"])
            assert "演示" in blob, f"演示参数来源 {sid} 须明确标注演示字样"
        else:
            n_ver += 1
        if item["is_point_in_time"]:
            assert DATE_RE.search(str(item["version_or_date"])), (
                f"时点型指标 {sid} 必须在版本/时点字段精确标注 YYYY-MM-DD 日期"
            )
        url = str(item["url"])
        assert url.startswith(("https://", "http://")) and " " not in url, f"URL 格式非法: {url}"
        assert urlparse(url).path not in ("", "/"), f"{sid} url 不得为裸域名首页，须指向具体页面/文件"
        gh_root = f"https://github.com/LHC-0305/{data['slug']}"
        assert url.rstrip("/") != gh_root, f"{sid} 内部链接不得只指仓库根目录，须指向具体文件"
        if url.startswith(gh_root + "/blob/main/"):
            rel_target = url[len(gh_root + "/blob/main/") :].split("#")[0]
            assert rel_target and (ROOT / rel_target).is_file(), f"{sid} 内部链接目标文件不存在: {rel_target}"
        for field in ("name", "metric_or_scope", "license", "evidence_note", "version_or_date"):
            assert str(item[field]).strip(), f"{sid} 的 {field} 不能为空"
        # 防外部报告提取残留的标记与分段编号（拼接写法避免脚本自匹配）
        blob = json.dumps(item, ensure_ascii=False)
        leak_tokens = ["<report" + " id=", "[span" + "_", "snip" + "pet=", "Mod" + "e 1 思考"]
        for tok in leak_tokens:
            assert tok not in blob, f"{sid} 含外部提取残留标记: {tok}"
    return n_ver, n_demo, n_pend


def repo_extra_checks(data: dict) -> None:
    """本仓专属：代码内常量、缓存元数据与来源表数值对账。"""
    import hashlib
    import json as _json

    by_id = {s["id"]: s for s in data["sources"]}
    for sid in ("openmeteo_jma_gsm_day1_snapshot", "openmeteo_era5_archive_snapshot"):
        mv = by_id[sid]["model_values"]
        meta = _json.loads((ROOT / mv["meta_json"]).read_text(encoding="utf-8"))
        digest = hashlib.sha256((ROOT / mv["rel_csv"]).read_bytes()).hexdigest()
        assert meta["rows"] == mv["rows"] and meta["csv_sha256"] == mv["sha256"]
        assert digest == mv["sha256"], f"{sid} 本地 CSV 哈希与来源表不一致"
    assert by_id["pvdaq_official_scada_ccby"]["used_in_model"] is False
    assert by_id["wcpd_noncommercial_license_pending"]["used_in_model"] is False

    # BEGIN extra handcheck hook
    import sys as _sys

    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    import numpy as _np

    from pv_forecast.data import load_nwp_forecast as _lnwp
    from pv_forecast.data import load_public_weather as _lera
    from pv_forecast.data import prepare_forecast_dataset as _prep
    from pv_forecast.data import split_time_series as _sts
    from pv_forecast.physics import PhysicsParams as _PP
    from pv_forecast.physics import cell_temperature_c as _ctc
    from pv_forecast.physics import clean_physics_ac_power_kw as _cleanp

    _p = _PP(enable_operational_perturbation=False)
    assert abs(float(_ctc(_np.array([-6.25]), _np.array([1000.0]), noct_c=_p.noct_c)[0]) - 25.0) < 1e-12
    assert abs(float(_cleanp(_np.array([1000.0]), _np.array([-6.25]), _p)[0]) - 86.0) < 1e-12
    _ds = _prep(_lnwp()[0], _PP(), obs_weather=_lera()[0])
    _m = _sts(_ds)
    _hm = {s["id"]: s for s in data["sources"]}["hand_split_hour_conservation"]["model_values"]
    assert (
        int(_m["train"].sum()) == _hm["train_h"]
        and int(_m["val"].sum()) == _hm["val_h"]
        and int(_m["test"].sum()) == _hm["test_h"]
    )
    assert int(_m["train"].sum()) + int(_m["val"].sum()) + int(_m["test"].sum()) == _hm["total_h"] == 26304
    # BEGIN extra handcheck hook
    _hm2 = {s["id"]: s for s in data["sources"]}["hand_split_hour_conservation"]["model_values"]
    assert _hm2["pool_h"] == _hm2["train_h"] + _hm2["val_h"] == 17520
    _ts_d = _ds["timestamp"]
    _y_col = "y_true_kw"
    assert int((_ts_d < __import__("pandas").Timestamp("2024-01-01")).sum()) == 17520
    for _key, _mk in (("train", "train_mean_kw"), ("val", "val_mean_kw"), ("test", "test_mean_kw")):
        assert round(float(_ds.loc[_m[_key], _y_col].mean()), 3) == _hm2[_mk], (
            f"{_key} 平均功率与来源表不一致"
        )
    assert _ts_d[_m["train"]].min() == __import__("pandas").Timestamp("2022-01-01 00:00")
    assert _ts_d[_m["train"]].max() == __import__("pandas").Timestamp("2023-08-07 23:00")
    assert _ts_d[_m["val"]].max() == __import__("pandas").Timestamp("2023-12-31 23:00")
    # END fix_block
    # END extra handcheck hook

    # CQR 白天欠覆盖负结果与冻结 JSON 及 README 对账
    _pvf_j = json.loads((ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))["advanced"][
        "raw"
    ]
    _pvf_mv = {s["id"]: s for s in data["sources"]}["negative_result_cqr_daytime_undercoverage"][
        "model_values"
    ]
    _pvf_it = _pvf_j["interval_table"]
    assert abs(_pvf_it[0]["白天PICP_pct"] - _pvf_mv["raw_day_picp_exact"]) < 1e-9
    assert abs(_pvf_it[1]["白天PICP_pct"] - _pvf_mv["naive_global_cqr_day_picp_exact"]) < 1e-9
    assert abs(_pvf_it[4]["白天PICP_pct"] - _pvf_mv["daylight_group_cqr_day_picp_exact"]) < 1e-9
    assert abs(_pvf_j["delta_cqr_naive_kw"] - _pvf_mv["naive_global_cqr_delta_kw"]) < 1e-12
    assert _pvf_it[1]["白天PICP_pct"] < _pvf_mv["nominal_coverage_pct"] - 4.6
    _pvf_rm = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "85.318" in _pvf_rm and "91.805" in _pvf_rm


def _replace_or_insert_block(readme_text: str, full_block: str, anchor_h2: str) -> str:
    """若 README 已有标记块则原地替换；否则插入指定 H2 小节末尾（幂等）。"""
    if BEGIN in readme_text and END in readme_text:
        i = readme_text.index(BEGIN)
        j = readme_text.index(END, i) + len(END)
        return readme_text[:i] + full_block + readme_text[j:]
    assert anchor_h2 in readme_text, f"README 找不到插入锚点标题: {anchor_h2}"
    h = readme_text.index(anchor_h2)
    nxt = readme_text.find("\n## ", h + len(anchor_h2))
    if nxt == -1:
        return readme_text.rstrip() + "\n\n" + full_block + "\n"
    return readme_text[:nxt].rstrip() + "\n\n" + full_block + "\n" + readme_text[nxt:]


def check_all() -> str:
    """执行离线全量校验，返回标准通过摘要字符串。"""
    data = load_data()
    n_ver, n_demo, n_pend = validate_data(data)
    repo_extra_checks(data)
    readme = README_PATH.read_text(encoding="utf-8")
    expected_block = render_full_block(data)
    assert BEGIN in readme and END in readme, "README 缺少 DATA_SOURCE_TABLE 标记块"
    i = readme.index(BEGIN)
    j = readme.index(END, i) + len(END)
    assert readme[i:j] == expected_block, (
        "README 来源表与 docs/data_sources.json 不一致，请运行 --update-readme"
    )
    # 禁止本机绝对路径泄露
    assert ("/" + "home/user/") not in json.dumps(data, ensure_ascii=False), "来源表含本机绝对路径"
    slug = data.get("slug", "repo")
    return (
        f"DATA_SOURCE_CHECK_PASS repo={slug} "
        f"sources={len(data['sources'])} verified={n_ver} demo={n_demo} pending={n_pend}"
    )


def online_probe() -> None:
    """人工可选联网探测：仅打印官方来源 URL 的 HTTP 可达状态，不修改仓库文件。"""
    data = load_data()
    for item in data["sources"]:
        if item["verification_status"] != "已复核":
            continue
        url = item["url"]
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (data-source-check)"})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                print(f"[{resp.status}] {item['id']} {url}")
        except Exception as exc:  # noqa: BLE001 - 人工诊断脚本打印原因即可
            print(f"[UNREACHABLE] {item['id']} {url} -> {type(exc).__name__}: {exc}")


def main() -> None:
    """命令行入口：互斥选择离线检查、README 更新或在线探测。"""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="离线校验 schema、常量与 README 同源")
    group.add_argument("--update-readme", action="store_true", help="根据 JSON 幂等回写 README 标记块")
    group.add_argument("--online", action="store_true", help="联网探测已复核官方链接可达性（不写文件）")
    parser.add_argument("--anchor-h2", default="", help="首次插入 README 来源表时的目标 H2 标题原文")
    args = parser.parse_args()
    if args.update_readme:
        assert args.anchor_h2, "--update-readme 首次插入需指定 --anchor-h2"
        text = README_PATH.read_text(encoding="utf-8")
        new_text = _replace_or_insert_block(text, render_full_block(load_data()), args.anchor_h2)
        README_PATH.write_text(new_text, encoding="utf-8")
        print(check_all())
    elif args.online:
        online_probe()
    else:
        print(check_all())


if __name__ == "__main__":
    main()
