from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from tools.schemas import ActionResult, EvidencePack, ParsedUserRequest


@dataclass
class CaseState:
    case_id: str
    session_id: str
    status: str = "CREATED"
    parsed_request: Optional[ParsedUserRequest] = None
    evidence_pack: Optional[EvidencePack] = None
    conversation_summary: Optional[str] = None
    final_answer_meta: Optional[ActionResult] = None
    # 직전 턴 Action이 번호 매긴 순서와 동일한 service_id (상세 1건일 때는 1개만)
    presented_service_ids: List[str] = field(default_factory=list)
    # 후보 2건 이상 목록을 마지막으로 보여 준 턴의 id들(상세 조회 후에도 다른 번호 선택에 사용)
    last_multicandidate_service_ids: List[str] = field(default_factory=list)


def case_state_to_json_dict(state: CaseState) -> dict[str, Any]:
    """Redis 등 JSON 저장용. Pydantic 모델은 dict로 평탄화."""
    return {
        "case_id": state.case_id,
        "session_id": state.session_id,
        "status": state.status,
        "parsed_request": state.parsed_request.to_json_dict() if state.parsed_request else None,
        "evidence_pack": state.evidence_pack.to_json_dict() if state.evidence_pack else None,
        "conversation_summary": state.conversation_summary,
        "final_answer_meta": state.final_answer_meta.model_dump(mode="json")
        if state.final_answer_meta
        else None,
        "presented_service_ids": list(state.presented_service_ids),
        "last_multicandidate_service_ids": list(state.last_multicandidate_service_ids),
    }


def case_state_from_json_dict(data: dict[str, Any]) -> CaseState:
    """case_state_to_json_dict 역직렬화."""
    pr = data.get("parsed_request")
    parsed = ParsedUserRequest.model_validate(pr) if pr is not None else None
    ep = data.get("evidence_pack")
    evidence = EvidencePack.model_validate(ep) if ep is not None else None
    fam = data.get("final_answer_meta")
    final = ActionResult.model_validate(fam) if fam is not None else None
    return CaseState(
        case_id=str(data["case_id"]),
        session_id=str(data["session_id"]),
        status=str(data.get("status") or "CREATED"),
        parsed_request=parsed,
        evidence_pack=evidence,
        conversation_summary=data.get("conversation_summary"),
        final_answer_meta=final,
        presented_service_ids=list(data.get("presented_service_ids") or []),
        last_multicandidate_service_ids=list(data.get("last_multicandidate_service_ids") or []),
    )


class CaseStateStore:
    """
    간단한 인메모리 Case 상태 저장소.
    초기 버전에서는 프로세스 메모리에 저장하며,
    필요하면 파일/DB 기반 persistence 로 확장할 수 있다.
    """

    def __init__(self) -> None:
        self._cases: Dict[str, CaseState] = {}
        self._session_active_case: Dict[str, str] = {}

    def create_case(self, case_id: str, session_id: str, initial_text: str) -> CaseState:
        state = CaseState(case_id=case_id, session_id=session_id)
        self._cases[case_id] = state
        self._session_active_case[session_id] = case_id
        return state

    def get_case(self, case_id: str) -> Optional[CaseState]:
        return self._cases.get(case_id)

    def get_active_case_id(self, session_id: str) -> Optional[str]:
        return self._session_active_case.get(session_id)

    def set_active_case_id(self, session_id: str, case_id: str) -> None:
        self._session_active_case[session_id] = case_id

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
        state = self._cases[case_id]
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


GLOBAL_STATE_STORE = CaseStateStore()

