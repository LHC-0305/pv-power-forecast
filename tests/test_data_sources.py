"""公开气象快照哈希、时间切分防泄漏证明与来源表一致性测试。"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from pv_forecast import __version__
from pv_forecast.data import (
    load_nwp_forecast,
    load_public_weather,
    prepare_forecast_dataset,
    split_time_series,
    split_uploaded_chronological,
)
from pv_forecast.physics import PhysicsParams

ROOT = Path(__file__).resolve().parents[1]


def test_verify_data_sources_and_snapshot_hashes() -> None:
    """来源核验脚本通过，本地两份公开气象快照 CSV 的 SHA-256 与来源表一致。"""
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_data_sources.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    manifest = json.loads((ROOT / "docs" / "data_sources.json").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in manifest["sources"]}
    assert by_id["pvdaq_official_scada_ccby"]["verification_status"] == "已复核"
    assert by_id["pvdaq_official_scada_ccby"]["used_in_model"] is False
    assert by_id["wcpd_noncommercial_license_pending"]["used_in_model"] is False


def test_version_rule_and_chronological_split_no_leakage() -> None:
    """包版本为 0.2.0 且训练/验证/测试三段时间严格递增、互不相交、样本数对账。"""
    assert __version__ == "0.2.0"
    nwp, _ = load_nwp_forecast()
    era5, _ = load_public_weather()
    dataset = prepare_forecast_dataset(nwp, PhysicsParams(), obs_weather=era5)
    masks = split_time_series(dataset, train_ratio=0.8)
    tr, va, te = masks["train"], masks["val"], masks["test"]
    assert (int(tr.sum()), int(va.sum()), int(te.sum())) == (14016, 3504, 8784)
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    ts = pd.DatetimeIndex(dataset["timestamp"])
    assert ts[tr].max() < ts[va].min() < ts[va].max() < ts[te].min()
    assert ts[te].min() == pd.Timestamp("2024-01-01 00:00")
    assert ts[te].max() == pd.Timestamp("2024-12-31 23:00")


def test_uploaded_chronological_split_ordering() -> None:
    """任意上传序列的时间切分同样满足训练、验证、测试时间严格递增与无交集。"""
    n = 1000
    df = pd.DataFrame({"timestamp": pd.date_range("2025-01-01", periods=n, freq="h")})
    m = split_uploaded_chronological(df, train_ratio=0.8)
    ts = pd.DatetimeIndex(df["timestamp"])
    tr, va, te = m["train"], m["val"], m["test"]
    assert not (tr & va).any() and not (tr & te).any() and not (va & te).any()
    assert ts[tr].max() < ts[va].min() and ts[va].max() < ts[te].min()
