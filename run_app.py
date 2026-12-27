"""Convenience Python launcher for Streamlit app (works without PATH activation)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> None:
    """Launch `streamlit run app.py` bound to localhost in headless-friendly mode."""
    repo = Path(__file__).resolve().parent
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(repo / "app.py"),
        "--server.address=127.0.0.1",
        "--server.port=8501",
    ]
    raise SystemExit(subprocess.call(cmd, cwd=str(repo)))


if __name__ == "__main__":
    main()
