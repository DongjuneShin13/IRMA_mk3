"""
세션·케이스 상태를 Redis에 저장 (다중 워커·재시작 후에도 대화 유지).

환경 변수:
  REDIS_URL — 설정 시 웹 API에서 이 저장소를 사용 (예: redis://localhost:6379/0)
  IRMA_REDIS_PREFIX — 키 접두어 (기본 irma)
  IRMA_REDIS_TTL_SEC — 케이스/세션 키 TTL 초 (기본 604800 = 7일)
"""

from __future__ import annotations

import json
import os
from typing import List, Optional

import redis

from infra.state_store import (
    CaseState,
    case_state_from_json_dict,
    case_state_to_json_dict,
)
from tools.schemas import ActionResult, EvidencePack, ParsedUserRequest


class RedisCaseStateStore:
    """CaseStateStore와 동일한 메서드 시그니처."""

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        prefix: Optional[str] = None,
        ttl_sec: Optional[int] = None,
    ) -> None:
        self._url = (url or os.getenv("REDIS_URL") or "").strip()
        if not self._url:
            raise RuntimeError("RedisCaseStateStore: REDIS_URL 이 필요합니다.")
        self._r = redis.from_url(self._url, decode_responses=True)
        self._prefix = (prefix or os.getenv("IRMA_REDIS_PREFIX") or "irma").strip() or "irma"
        self._ttl = int(ttl_sec or os.getenv("IRMA_REDIS_TTL_SEC") or "604800")

    def _case_key(self, case_id: str) -> str:
        return f"{self._prefix}:case:{case_id}"

    def _sess_active_key(self, session_id: str) -> str:
        return f"{self._prefix}:sess:{session_id}:active_case"

    def _touch(self, key: str) -> None:
        self._r.expire(key, self._ttl)

    def create_case(self, case_id: str, session_id: str, initial_text: str) -> CaseState:
        state = CaseState(case_id=case_id, session_id=session_id)
        raw = json.dumps(case_state_to_json_dict(state), ensure_ascii=False)
        ck = self._case_key(case_id)
        sk = self._sess_active_key(session_id)
        pipe = self._r.pipeline()
        pipe.set(ck, raw, ex=self._ttl)
        pipe.set(sk, case_id, ex=self._ttl)
        pipe.execute()
        return state

    def get_case(self, case_id: str) -> Optional[CaseState]:
        raw = self._r.get(self._case_key(case_id))
        if not raw:
            return None
        self._touch(self._case_key(case_id))
        return case_state_from_json_dict(json.loads(raw))

    def get_active_case_id(self, session_id: str) -> Optional[str]:
        sk = self._sess_active_key(session_id)
        cid = self._r.get(sk)
        if cid:
            self._touch(sk)
        return cid

    def set_active_case_id(self, session_id: str, case_id: str) -> None:
        sk = self._sess_active_key(session_id)
        self._r.set(sk, case_id, ex=self._ttl)

    def update_case(
        self,
        case_id: str,
        *,
        status: Optional[str] = None,
        parsed_request: Optional[ParsedUserRequest] = None,
        evidence_pack: Optional[EvidencePack] = None,
        conversation_summary: Optional[str] = None,
        final_answer_meta: Optional[ActionResult] = None,
        presented_service_ids: Optional[List[str]] = None,
        last_multicandidate_service_ids: Optional[List[str]] = None,
    ) -> None:
        ck = self._case_key(case_id)
        raw = self._r.get(ck)
        if not raw:
            raise KeyError(f"case not found: {case_id}")
        state = case_state_from_json_dict(json.loads(raw))
        if status is not None:
            state.status = status
        if parsed_request is not None:
            state.parsed_request = parsed_request
        if evidence_pack is not None:
            state.evidence_pack = evidence_pack
        if conversation_summary is not None:
            state.conversation_summary = conversation_summary
        if final_answer_meta is not None:
            state.final_answer_meta = final_answer_meta
        if presented_service_ids is not None:
            state.presented_service_ids = list(presented_service_ids)
        if last_multicandidate_service_ids is not None:
            state.last_multicandidate_service_ids = list(last_multicandidate_service_ids)
        self._r.set(ck, json.dumps(case_state_to_json_dict(state), ensure_ascii=False), ex=self._ttl)

    def next_turn_index(self, session_id: str) -> int:
        """세션별 턴 번호 (run_turn turn_index)."""
        key = f"{self._prefix}:sess:{session_id}:turn"
        n = int(self._r.incr(key))
        self._r.expire(key, self._ttl)
        return n

    def reset_turn_index(self, session_id: str) -> None:
        self._r.delete(f"{self._prefix}:sess:{session_id}:turn")
