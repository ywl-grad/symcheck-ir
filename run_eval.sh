#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
if [ -x ".venv/bin/python" ]; then
  PYTHON_BIN=".venv/bin/python"
fi

echo "[1/2] 确认并生成 28 组基准测试用例..."
"$PYTHON_BIN" scripts/generate_benchmarks.py

echo "[2/2] 运行全量评测与双梯度扩展性（含 Fast-Path 消融）实验..."
"$PYTHON_BIN" scripts/run_eval.py
