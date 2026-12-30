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

# Test count locks (collected items vs AST-defined test functions; measured via pytest --collect-only)
_EXPECTED_PYTEST_COLLECTED = 89
_EXPECTED_TEST_FUNCTION_DEFS = 82
_TEST_COUNT_BEGIN = "<!-- BEGIN:TEST_COUNT -->"
_TEST_COUNT_END = "<!-- END:TEST_COUNT -->"
_EXT_BEGIN = "<!-- BEGIN:EXTERNAL_VALIDATION -->"
_EXT_END = "<!-- END:EXTERNAL_VALIDATION -->"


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
            scope = f"{item['metric_or_scope']}｜{str(item['value']).strip()}"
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

    check_external_validation_locks(data)


def _count_ast_test_functions() -> int:
    """Count test_* function definitions in tests/test_*.py via AST (unexpanded by parametrize)."""
    import ast as _ast

    total = 0
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        tree = _ast.parse(f.read_text(encoding="utf-8"))
        for node in _ast.walk(tree):
            if isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                total += 1
    return total


def render_test_count_block() -> str:
    """Render test count declaration block separating pytest collected items from function definitions."""
    n_defs = _count_ast_test_functions()
    lines = [
        _TEST_COUNT_BEGIN,
        f"> **测试计数声明（两种口径分开，勿混用）**：`pytest --collect-only` 实测收集测试项数 **{_EXPECTED_PYTEST_COLLECTED}** 项；"
        f"源码 AST 统计的 `test_*` 函数定义数为 **{n_defs}** 个（差值 {_EXPECTED_PYTEST_COLLECTED - n_defs} 项来自参数化 `parametrize` 展开；"
        f"含新增外部数据校验测试 8 个函数）。全量通过数以实跑 `pytest -q` 汇总行为准。",
        _TEST_COUNT_END,
    ]
    return "\n".join(lines) + "\n"


def _load_script_module(script_rel: str, alias: str):
    """Load a scripts/*.py file as module for constant comparison."""
    import importlib.util as _ilu

    spec = _ilu.spec_from_file_location(alias, ROOT / script_rel)
    mod = _ilu.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def render_external_block_from_file() -> str:
    """Render external validation README block from committed results JSON."""
    import json as _json
    import sys as _sys

    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    mod = _load_script_module("scripts/run_external_validation.py", "run_ext_val_verify")
    res_path = ROOT / "docs" / "external_validation_results.json"
    assert res_path.is_file(), "缺少 docs/external_validation_results.json（须先实跑外部对照脚本生成）"
    results = _json.loads(res_path.read_text(encoding="utf-8"))
    return mod.render_external_validation_block(results)


def check_external_validation_locks(data: dict) -> None:
    """Three-way lock: scripts constants <-> manifest <-> results JSON & README blocks."""
    by_id = {s["id"]: s for s in data["sources"]}
    ext_items = [s for s in data["sources"] if s.get("role") == "external_validation"]
    assert len(ext_items) == 2, f"external_validation 角色条目应恰为 2 条，实际 {len(ext_items)}"
    for s in ext_items:
        assert s["used_in_model"] is False, f"外部对照条目 {s['id']} 严禁 used_in_model=true"
    assert by_id["pvdaq_oedi_lake_external_validation"]["verification_status"] == "已复核"
    assert by_id["pvod_v1_scidb_external_validation"]["verification_status"] == "待核验"
    assert by_id["pvod_v1_scidb_external_validation"]["used_in_model"] is False

    pvod_mod = _load_script_module("scripts/fetch_pvod_external.py", "pvod_fetch_verify")
    pvdaq_mod = _load_script_module("scripts/fetch_pvdaq_external.py", "pvdaq_fetch_verify")
    pvod_mv = by_id["pvod_v1_scidb_external_validation"]["model_values"]
    assert pvod_mod.PVOD_EXPECTED_MD5 == pvod_mv["md5"], "PVOD MD5 在脚本与 manifest 不一致"
    assert pvod_mod.PVOD_EXPECTED_SIZE_BYTES == pvod_mv["size_bytes"]
    assert pvod_mv["md5"] == "5cb8ebfb4cdc99973deacf1bea8bacc3", "PVOD 期望官方 MD5 被改动"
    assert pvod_mv["size_bytes"] == 7983824
    assert pvod_mv["allowed_feature_prefix"] == "lmd_" and pvod_mv["disabled_feature_prefix"] == "nwp_"
    assert pvod_mv["mw_to_kw_factor"] == 1000 and pvod_mv["utc_offset_hours"] == 8

    pv_mv = by_id["pvdaq_oedi_lake_external_validation"]["model_values"]
    assert pv_mv["fuse_ratio_range"] == [pvdaq_mod.RATIO_MIN, pvdaq_mod.RATIO_MAX]
    assert abs(pv_mv["fuse_max_yoy_rel_change"] - pvdaq_mod.MAX_YOY_REL_CHANGE) < 1e-12
    assert pv_mv["licenses"] == {"data_gov": "CC BY 4.0", "aws_registry": "CC BY 3.0 US"}
    assert set(pv_mv["sites"]) == set(pvdaq_mod.PRECONFIGURED_SITES)
    for sk, scfg in pvdaq_mod.PRECONFIGURED_SITES.items():
        m_site = pv_mv["sites"][sk]
        assert m_site["expected_csv_sha256"] == scfg["expected_csv_sha256"]
        assert m_site["nameplate_kw"] == scfg["nameplate_kw"]
        assert m_site["years"] == scfg["years"]

    import json as _json

    results = _json.loads((ROOT / "docs" / "external_validation_results.json").read_text(encoding="utf-8"))
    assert (
        results["datasets"]["pvod"]["status"] == "blocked" and results["datasets"]["pvod"]["metrics"] is None
    )
    assert results["datasets"]["pvod"]["expected_md5"] == pvod_mod.PVOD_EXPECTED_MD5
    p_st = results["datasets"]["pvdaq"]["stations"]
    assert set(p_st) == set(pvdaq_mod.PRECONFIGURED_SITES)
    for sk, st in p_st.items():
        assert st["csv_sha256"] == pvdaq_mod.PRECONFIGURED_SITES[sk]["expected_csv_sha256"]
        assert st["fuse_check"]["passed"] is True

    readme_now = README_PATH.read_text(encoding="utf-8")
    expected_ext = render_external_block_from_file()
    assert _EXT_BEGIN in readme_now and _EXT_END in readme_now, "README 缺外部对照标记块"
    i = readme_now.index(_EXT_BEGIN)
    j = readme_now.index(_EXT_END, i) + len(_EXT_END)
    assert readme_now[i:j] == expected_ext.rstrip("\n"), (
        "README 外部对照指标与 docs/external_validation_results.json 不一致"
    )
    assert "0.9392" in readme_now and "非实测 SCADA" in readme_now
    assert pvod_mod.PVOD_EXPECTED_MD5 in readme_now, "README 未写明 PVOD 官方期望 MD5"

    assert _count_ast_test_functions() == _EXPECTED_TEST_FUNCTION_DEFS
    expected_tc = render_test_count_block()
    assert _TEST_COUNT_BEGIN in readme_now and _TEST_COUNT_END in readme_now, "README 缺测试计数声明块"
    ti = readme_now.index(_TEST_COUNT_BEGIN)
    tj = readme_now.index(_TEST_COUNT_END, ti) + len(_TEST_COUNT_END)
    assert readme_now[ti:tj] == expected_tc.rstrip("\n")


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
        if _TEST_COUNT_BEGIN in new_text and _TEST_COUNT_END in new_text:
            i = new_text.index(_TEST_COUNT_BEGIN)
            j = new_text.index(_TEST_COUNT_END, i) + len(_TEST_COUNT_END)
            new_text = new_text[:i] + render_test_count_block().rstrip("\n") + new_text[j:]
        if _EXT_BEGIN in new_text and _EXT_END in new_text:
            i = new_text.index(_EXT_BEGIN)
            j = new_text.index(_EXT_END, i) + len(_EXT_END)
            new_text = new_text[:i] + render_external_block_from_file().rstrip("\n") + new_text[j:]
        README_PATH.write_text(new_text, encoding="utf-8")
        print(check_all())
    elif args.online:
        online_probe()
    else:
        print(check_all())


if __name__ == "__main__":
    main()
