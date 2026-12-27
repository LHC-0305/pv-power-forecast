"""Lock-step verification of probabilistic benchmark JSON/PNG/README and runnable examples."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_export_module():
    path = ROOT / "scripts" / "export_advanced_benchmark.py"
    spec = importlib.util.spec_from_file_location("export_advanced_benchmark", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_probabilistic_advanced_snapshot_lockstep():
    """README advanced section must match JSON snapshot byte-for-byte, legacy keys untouched."""
    mod = _load_export_module()
    assert mod.check_existing() == []
    doc = json.loads((ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))
    assert "advanced" in doc and "raw" in doc and "check_strings" in doc and "environment" in doc
    for p in doc["png_files"]:
        assert (ROOT / "docs" / "images" / p).exists()


def test_probabilistic_check_cli_and_example_script(tmp_path: Path):
    r0 = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_advanced_benchmark.py"), "--check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert r0.returncode == 0, r0.stderr + r0.stdout

    out_dir = tmp_path / "csvs"
    r1 = subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "run_probabilistic_demo.py"),
            "--quick",
            "--csv-dir",
            str(out_dir),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=200,
        check=False,
    )
    assert r1.returncode == 0, r1.stderr + r1.stdout
    for fname in (
        "prob_point_metrics.csv",
        "prob_interval_comparison.csv",
        "prob_walk_forward.csv",
        "prob_test_detail_sample.csv",
    ):
        assert (out_dir / fname).exists() and (out_dir / fname).stat().st_size > 100
