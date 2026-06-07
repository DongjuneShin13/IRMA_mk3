from __future__ import annotations

import os
import uuid
from dataclasses import asdict, dataclass
from typing import Any, List, Optional

from agents.action_agent import (
    action_chain,
    compute_presented_service_ids,
    is_complaint_detail_failed_pack,
    should_present_multicandidate_selection,
)
from agents.knowledge_agent import knowledge_chain
from agents.supervisor_agent import supervisor_chain
from infra.logging_tool import log_step
from infra.pii_masker import mask
from infra.state_store import GLOBAL_STATE_STORE
from tools.schemas import ActionResult, EvidencePack, ParsedUserRequest


def _inner_quiet() -> bool:
    return os.environ.get("IRMA_QUIET_INNER", "") == "1"


@dataclass
class TurnTrace:
    """한 턴 종료 직후 케이스 스냅샷(평가·로그용)."""

    session_id: str
    case_id: str
    turn_index: int
    user_input: str
    reply: str
    session_status: str
    follow_up_only: bool
    parsed_request: Optional[dict[str, Any]]
    evidence_item_count: int
    evidence_top_service_ids: List[str]
    presented_service_ids: List[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_turn_traced(user_input: str, session_id: str, turn_index: int) -> TurnTrace:
    """run_turn과 동일 호출이며, 턴 이후 파싱·증거 스냅샷을 함께 돌려준다."""
    reply = run_turn(user_input=user_input, session_id=session_id, turn_index=turn_index)
    cid = GLOBAL_STATE_STORE.get_active_case_id(session_id)
    if cid is None:
        raise RuntimeError("활성 case_id 없음")
    st = GLOBAL_STATE_STORE.get_case(cid)
    if st is None:
        raise RuntimeError("CaseState 없음")

    pr_dump = st.parsed_request.model_dump() if st.parsed_request else None
    ev_top: List[str] = []
    if st.evidence_pack and st.evidence_pack.items:
        for it in st.evidence_pack.items[:5]:
            sid = it.service.service_id if it.service else None
            if sid:
                ev_top.append(str(sid))
    ev_n = len(st.evidence_pack.items) if st.evidence_pack else 0
    follow_up_only = st.status == "SUPERVISOR_DONE"

    return TurnTrace(
        session_id=session_id,
        case_id=cid,
        turn_index=turn_index,
        user_input=user_input,
        reply=reply,
        session_status=st.status,
        follow_up_only=follow_up_only,
        parsed_request=pr_dump,
        evidence_item_count=ev_n,
        evidence_top_service_ids=ev_top,
        presented_service_ids=list(st.presented_service_ids or []),
    )


def run_turn(
    user_input: str,
    session_id: str,
    turn_index: int,
    *,
    state_store: Any = None,
) -> str:
    """state_store 가 있으면 웹(Redis 등)에서 넘긴 저장소를 사용, 없으면 GLOBAL_STATE_STORE."""
    store: Any = state_store if state_store is not None else GLOBAL_STATE_STORE
    active_case_id: Optional[str] = store.get_active_case_id(session_id)
    if active_case_id is None:
        active_case_id = str(uuid.uuid4())
        store.create_case(
            case_id=active_case_id,
            session_id=session_id,
            initial_text=user_input,
        )

    case_state = store.get_case(active_case_id)
    assert case_state is not None

    masked_input = mask(user_input)

    # Supervisor: user_input → ParsedUserRequest
    previous_request: Optional[ParsedUserRequest] = case_state.parsed_request
    previous_evidence_pack = case_state.evidence_pack
    presented_service_ids: list[str] = list(case_state.presented_service_ids or [])
    last_mc: list[str] = list(case_state.last_multicandidate_service_ids or [])
    parsed_request: ParsedUserRequest = supervisor_chain.invoke(
        {
            "user_input": masked_input,
            "previous_request": previous_request,
            "previous_evidence_pack": previous_evidence_pack,
            "presented_service_ids": presented_service_ids,
            "last_multicandidate_service_ids": last_mc,
        },
    )
    supervisor_follow_up = bool(
        parsed_request.follow_up_needed and parsed_request.follow_up_questions
    )
    store.update_case(
        active_case_id,
        status="SUPERVISOR_DONE",
        parsed_request=parsed_request,
        # 재질문 단계에서는 번호 선택 해석을 쓰지 않도록 제시 목록 초기화
        presented_service_ids=[] if supervisor_follow_up else None,
    )
    log_step(
        session_id=session_id,
        case_id=active_case_id,
        turn_index=turn_index,
        step="supervisor",
        input_payload={"user_input": masked_input},
        output_payload=parsed_request.model_dump(),
    )

    # follow_up_needed 시 재질문을 사용자에게 바로 전달, Knowledge/Action은 생략
    if supervisor_follow_up:
        follow_up_text = "\n".join(parsed_request.follow_up_questions)
        return follow_up_text

    # Knowledge: ParsedUserRequest → EvidencePack
    evidence_pack: EvidencePack = knowledge_chain.invoke({"parsed_request": parsed_request})
    n_items = len(evidence_pack.items)
    if n_items == 0:
        if not _inner_quiet():
            print("[경고] DB 검색 결과 없음 - EvidencePack 비어 있음")
        log_step(
            session_id=session_id,
            case_id=active_case_id,
            turn_index=turn_index,
            step="knowledge_empty",
            input_payload={"parsed_request": parsed_request.model_dump(), "warning": "EvidencePack 비어 있음"},
            output_payload={"mapping_summary": evidence_pack.mapping_summary},
        )
    else:
        names = ", ".join(e.service.name for e in evidence_pack.items[:3])
        has_detail = sum(1 for e in evidence_pack.items if e.service.docs_required or e.service.channel or e.service.target_desc)
        if not _inner_quiet():
            print(f"[DB] EvidencePack {n_items}건 (상세있음 {has_detail}건): {names}")
    store.update_case(
        active_case_id,
        status="KNOWLEDGE_DONE",
        evidence_pack=evidence_pack,
    )
    log_step(
        session_id=session_id,
        case_id=active_case_id,
        turn_index=turn_index,
        step="knowledge",
        input_payload={"parsed_request": parsed_request.model_dump()},
        output_payload=evidence_pack.model_dump(),
    )

    # Action: ParsedUserRequest + EvidencePack → ActionResult
    conversation_summary = case_state.conversation_summary
    action_result: ActionResult = action_chain.invoke(
        {
            "user_input": masked_input,
            "parsed_request": parsed_request,
            "evidence_pack": evidence_pack,
            "conversation_summary": conversation_summary,
        },
    )
    new_summary = action_result.conversation_summary or case_state.conversation_summary
    next_presented = compute_presented_service_ids(evidence_pack, action_result)
    n_ev = len(evidence_pack.items)
    last_mc_update: list[str] | None = None
    if is_complaint_detail_failed_pack(evidence_pack):
        last_mc_update = []
    elif should_present_multicandidate_selection(parsed_request, n_ev):
        last_mc_update = list(next_presented)
    elif n_ev == 0:
        last_mc_update = []

    upd_kw: dict = dict(
        status="ACTION_DONE",
        conversation_summary=new_summary,
        final_answer_meta=action_result,
        presented_service_ids=next_presented,
    )
    if last_mc_update is not None:
        upd_kw["last_multicandidate_service_ids"] = last_mc_update
    store.update_case(active_case_id, **upd_kw)
    log_step(
        session_id=session_id,
        case_id=active_case_id,
        turn_index=turn_index,
        step="action",
        input_payload={
            "user_input": masked_input,
            "parsed_request": parsed_request.model_dump(),
            "evidence_pack": evidence_pack.model_dump(),
        },
        output_payload=action_result.model_dump(),
    )

    return action_result.answer_text

