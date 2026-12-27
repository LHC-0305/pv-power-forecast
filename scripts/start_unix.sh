#!/usr/bin/env bash
# One-click Linux/macOS bootstrap & launcher for PV Power Forecast.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

VENV_DIR="${REPO_ROOT}/.venv"
VENV_PY="${VENV_DIR}/bin/python"

if [[ ! -x "${VENV_PY}" ]]; then
  echo "[1/3] Creating virtual environment .venv ..."
  python3 -m venv "${VENV_DIR}"
fi

if ! "${VENV_PY}" -m pip --version >/dev/null 2>&1; then
  echo "[1/3] Bootstrapping pip via ensurepip ..."
  "${VENV_PY}" -m ensurepip --upgrade
fi

HASH_FILE="${VENV_DIR}/.requirements.sha256"
REQ_HASH="$(sha256sum requirements.txt 2>/dev/null | awk '{print $1}' || shasum -a 256 requirements.txt | awk '{print $1}')"
OLD_HASH=""
if [[ -f "${HASH_FILE}" ]]; then
  OLD_HASH="$(tr -d '[:space:]' < "${HASH_FILE}")"
fi

if [[ "${REQ_HASH}" != "${OLD_HASH}" ]]; then
  echo "[2/3] Installing dependencies from requirements.txt ..."
  "${VENV_PY}" -m pip install --upgrade pip
  "${VENV_PY}" -m pip install -r requirements.txt
  printf '%s' "${REQ_HASH}" > "${HASH_FILE}"
else
  echo "[2/3] Dependencies already up to date."
fi

echo "[3/3] Starting Streamlit at http://127.0.0.1:8501 ..."
exec "${VENV_PY}" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
