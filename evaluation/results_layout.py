"""
evaluation/results/ 아래 하위 폴더 규칙.

- scripts/   : main.py --script 용 .txt, *_meta.json
- traces/    : main.py --trace-json 출력 (*.json)
- summaries/ : trace_summary (*.summary.json, *.summary.md)
- eval/      : eval_from_xlsx_v1 등 CSV 기본 출력
"""

from __future__ import annotations

from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"
SCRIPTS_DIR = RESULTS_DIR / "scripts"
TRACES_DIR = RESULTS_DIR / "traces"
SUMMARIES_DIR = RESULTS_DIR / "summaries"
EVAL_CSV_DIR = RESULTS_DIR / "eval"
