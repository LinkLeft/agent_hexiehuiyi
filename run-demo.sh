#!/usr/bin/env bash
# macOS/Linux counterpart of run-demo.ps1: run the offline orchestration demo.
set -euo pipefail
cd "$(dirname "$0")"
QUESTION="${1:-验证投研资料检索与补充检索流程}"
if [ ! -x .venv/bin/python ]; then
  echo "请先按 README 建立独立 Python 环境（.venv/bin/python 不存在）。" >&2
  exit 1
fi
.venv/bin/python -m research_agent demo --question "$QUESTION"
