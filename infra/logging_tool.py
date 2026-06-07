from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, Optional


def log_step(
    *,
    session_id: str,
    case_id: str,
    turn_index: int,
    step: str,
    input_payload: Any,
    output_payload: Any,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """
    구조화된 로그 한 줄을 표준 출력으로 남긴다.
    필요하면 파일 출력이나 로그 수집기로 교체할 수 있다.
    평가/스크립트 모드에서 `IRMA_LOG_STEPS=0` 이면 출력하지 않는다.
    """
    if os.environ.get("IRMA_LOG_STEPS", "1") == "0":
        return
    record = {
        "ts": datetime.utcnow().isoformat(),
        "session_id": session_id,
        "case_id": case_id,
        "turn_index": turn_index,
        "step": step,
        "input": input_payload,
        "output": output_payload,
        "metadata": metadata or {},
    }
    sys.stdout.write(json.dumps(record, ensure_ascii=False) + "\n")

