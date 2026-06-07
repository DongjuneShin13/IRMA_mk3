from __future__ import annotations

import os
import re
from typing import List, NamedTuple, Optional, Tuple

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

from config.prompts import ACTION_SYSTEM_PROMPT
from tools.external_search_tool import search_public_service_site
from tools.schemas import ActionResult, EvidencePack, EvidenceItem, ParsedUserRequest, ServiceRecord

class ExternalWebFill(NamedTuple):
    """웹 검색으로 채운 필드 한 건(답변 하단 블록용). DB 근거팩과 섞지 않음."""

    label_ko: str
    value: str
    source_url: str

# Action 프롬프트에 넣는 `케이스` JSON 형식 (ParsedUserRequest.to_action_case_dict / to_action_case_json_str)
# 필수 키: intent, preferred_method (값 없을 수 있음 → null)
# {
#   "data_source": "COMPLAINT" | "SUBSIDY" | null,
#   "intent": "서비스조회" | "신청방법안내" | "구비서류안내" | "자격요건확인" | "비용안내" | "기타" | null,
#   "preferred_method": "방문" | "인터넷" | "우편" | "무인발급기" | null,
#   "service_keyword": string | null,
#   ... (나머지는 to_action_case_dict 참고)
# }

def _build_model() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.4)

def _build_parser() -> PydanticOutputParser[ActionResult]:
    return PydanticOutputParser(pydantic_object=ActionResult)

def _build_prompt(parser: PydanticOutputParser[ActionResult]) -> ChatPromptTemplate:
    # { }를 이스케이프 (템플릿 변수로 해석 방지) - 시스템 프롬프트와 format_instructions 모두
    def escape_braces(s: str) -> str:
        return s.replace("{", "{{").replace("}", "}}")

    sys_prompt = escape_braces(ACTION_SYSTEM_PROMPT)
    fmt = escape_braces(parser.get_format_instructions())
    template = f"""{sys_prompt}

{fmt}

[이번 턴 근거팩 항목 개수: {{item_count}}]
- 개수가 1이면: 번호 목록·「검색된 서비스 후보」·「아래 후보 중 원하시는 서비스」류 문구를 쓰지 말고, 단일 서비스 상세 안내만 작성하세요.
- 개수가 2 이상이면: answer_text에 실제로 번호를 붙여 제시한 서비스만, 그 번호 순서와 동일하게 ordered_services에 표시명을 나열하세요. (답에 없는 후보는 ordered_services에 넣지 마세요.)

케이스:
{{case}}

[근거팩 - DB 검색 결과. 아래 구비서류·신청수단 등을 답변에 반드시 인용하세요]
{{evidence_pack}}

이전 대화 요약(있다면):
{{conversation_summary}}

사용자 질문:
{{user_input}}
"""
    return ChatPromptTemplate.from_template(template)

def is_complaint_detail_failed_pack(pack: EvidencePack) -> bool:
    """
    민원 텍스트 검색은 됐으나 본 테이블 상세 조회에 전부 실패한 근거팩.
    (이름만 COMPLAINT_* 이고 구비서류 등이 비어 있는 상태)
    """
    if not pack.items:
        return False
    for it in pack.items:
        ds = (it.service.data_source or "").strip().upper()
        if ds != "COMPLAINT":
            return False
        w = it.why_matched or ""
        if "상세 조회 실패" not in w:
            return False
    return True

def _subsidy_region_place_label(metropolitan: str | None) -> str:
    """안내 문장용 짧은 지역명 (예: 서울특별시 → 서울)."""
    m = (metropolitan or "").strip()
    if not m:
        return "해당 지역"
    if "서울" in m:
        return "서울"
    for suf in ("특별자치도", "특별자치시", "특별시", "광역시"):
        if m.endswith(suf):
            core = m[: -len(suf)].strip()
            return core if core else m
    if m.endswith("도") and len(m) > 1:
        return m
    return m

def _docs_required_teaser(docs: str | None, max_len: int = 100) -> str:
    """구비서류 본문에서 목록용 한 줄 티저만 추출(유형없음·태그 제거)."""
    if not docs or not str(docs).strip():
        return ""
    d = " ".join(str(docs).split())
    d = re.sub(r"1\.\s*유형없음\s*", "", d, flags=re.IGNORECASE)
    d = re.sub(r"<[^>]+>", " ", d)
    d = " ".join(d.split()).strip(" -·")
    if not d:
        return ""
    return (d[: max_len - 1] + "…") if len(d) > max_len else d

def _complaint_description_from_search_text(
    text: Optional[str],
    service_name: str,
    *,
    max_len: int = 140,
) -> Optional[str]:
    """
    complaint_index·detail 의 search_text(마크다운)에서 '서비스명'이 아닌 섹션의 첫 본문 bullet을 민원 설명으로 사용.
    """
    if not text or not str(text).strip():
        return None
    t = str(text).strip()
    blocks = re.split(r"(?=^###\s*[^\n]+\s*$)", t, flags=re.MULTILINE)
    name_nf = re.sub(r"\s+", "", (service_name or "").strip())
    skip_substrings = ("서비스명", "민원명", "처리기관", "담당기관", "접수기관", "문의")
    best: Optional[str] = None
    best_len = 0
    for block in blocks:
        block = block.strip()
        if not block.startswith("###"):
            continue
        first_line = block.split("\n", 1)[0].strip()
        mhead = re.match(r"^###\s*(.+?)\s*$", first_line)
        if not mhead:
            continue
        heading = (mhead.group(1) or "").strip()
        if any(x in heading for x in skip_substrings):
            continue
        rest = block.split("\n", 1)[1] if "\n" in block else ""
        for line in rest.split("\n"):
            line = line.strip()
            if not line.startswith("-"):
                continue
            cand = line[1:].strip()
            if not cand:
                continue
            cand_one = " ".join(cand.split())
            if len(cand_one) < 16:
                continue
            c_nf = re.sub(r"\s+", "", cand_one)
            if name_nf and (c_nf == name_nf or (name_nf in c_nf and len(cand_one) <= len(name_nf) + 6)):
                continue
            if len(cand_one) > best_len:
                best = cand_one
                best_len = len(cand_one)
    if not best:
        return None
    return (best[: max_len - 1] + "…") if len(best) > max_len else best

def _complaint_fallback_matter_sentence(name: str) -> str:
    """DB에 별도 설명이 없을 때 업무명 기준의 짧은 안내(기관 나열 대신)."""
    n = " ".join((name or "").strip().split())
    if not n:
        return "해당 민원의 구체적 내용은 번호를 선택하시면 안내해 드립니다."
    return f"{n}에 대한 민원입니다."

def _complaint_issuance_teaser(issuance: Optional[str]) -> Optional[str]:
    v = (issuance or "").strip()
    if not v or v in ("없음", "해당없음", "-"):
        return None
    one = " ".join(v.split())
    return (one[:110] + "…") if len(one) > 110 else one

def _complaint_legal_one_liner(legal: Optional[str]) -> Optional[str]:
    if not (legal or "").strip():
        return None
    line = re.split(r"[\n\r]+", legal.strip())[0].strip()
    line = re.sub(r"^\d+\.\s*", "", line)
    line = " ".join(line.split())
    if len(line) < 8:
        return None
    if len(line) > 100:
        line = line[:97] + "…"
    return f"법적 근거: {line}"

def _complaint_list_brief(s: ServiceRecord) -> str:
    """민원 레코드용 보조 한 줄(담당·신청경로) — 설명 필드가 전혀 없을 때만 사용."""
    chunks: list[str] = []
    mag = (s.managing_agency_name or "").strip()
    dept = (s.department_name or "").strip()
    if mag and dept:
        if dept.startswith(mag) or mag in dept:
            chunks.append(dept)
        else:
            chunks.append(f"{mag} · {dept}")
    elif mag:
        chunks.append(mag)
    elif dept:
        chunks.append(dept)

    ch = (s.channel or "").strip()
    if ch:
        ch_compact = re.sub(r",\s*", "·", ch)
        chunks.append(f"신청 {ch_compact}")

    fee = (s.fee or "").strip()
    if fee:
        if fee == "수수료 없음":
            chunks.append("수수료 없음")
        elif len(fee) <= 36:
            chunks.append(fee)

    if chunks:
        out = " · ".join(chunks)
        out = " ".join(out.split())
        return (out[:125] + "…") if len(out) > 125 else out

    lb = (s.legal_basis or "").strip()
    if lb:
        line = re.split(r"[\n\r]+", lb)[0].strip()
        line = " ".join(line.split())
        line = re.sub(r"^\d+\.\s*", "", line)
        if line:
            return (line[:118] + "…") if len(line) > 118 else line

    proc = (s.processing or "").strip()
    if proc:
        line = re.split(r"[\n\r]+", proc)[0].strip()
        line = " ".join(line.split())
        if line:
            return (line[:100] + "…") if len(line) > 100 else line

    teaser = _docs_required_teaser(s.docs_required, max_len=110)
    if teaser:
        return teaser
    return ""

def _candidate_brief_from_item(item: EvidenceItem) -> str:
    """다후보 목록 한 줄에 붙일 요약 (DB 필드 우선순위). SUBSIDY·COMPLAINT 모두 '서비스명 - 짧은 설명' 톤."""
    s = item.service
    ds = (s.data_source or "").strip().upper()

    if ds == "COMPLAINT":
        matter = _complaint_description_from_search_text(s.search_text, s.name)
        if not matter and (s.target_desc or "").strip():
            td = (s.target_desc or "").strip()
            if "###" in td:
                matter = _complaint_description_from_search_text(td, s.name)
            else:
                one = " ".join(td.split())
                if len(one) >= 14:
                    matter = (one[:120] + "…") if len(one) > 120 else one
        if matter:
            return matter
        matter = _complaint_issuance_teaser(s.issuance_output)
        if matter:
            return matter
        matter = _complaint_legal_one_liner(s.legal_basis)
        if matter:
            return matter

    for field_key, raw in (
        ("service_summary", s.service_summary),
        ("support_target", s.support_target),
        ("service_purpose", s.service_purpose),
        ("target_desc", s.target_desc),
        ("service_content", s.service_content),
    ):
        if (
            ds == "COMPLAINT"
            and field_key == "target_desc"
            and (raw or "").strip()
            and "###" in str(raw)
        ):
            continue
        t = (raw or "").strip()
        if t:
            one = " ".join(t.split())
            return (one[:120] + "…") if len(one) > 120 else one

    if ds == "COMPLAINT":
        if s.docs_required:
            teaser = _docs_required_teaser(s.docs_required, max_len=100)
            if teaser:
                return teaser
        c = _complaint_list_brief(s)
        if c:
            return c
        return _complaint_fallback_matter_sentence(s.name or "")

    if s.docs_required:
        teaser = _docs_required_teaser(s.docs_required, max_len=100)
        if teaser:
            return teaser
        d = " ".join((s.docs_required or "").strip().split())
        if d:
            return (d[:100] + "…") if len(d) > 100 else d
    if s.channel:
        ch = " ".join((s.channel or "").strip().split())
        return (ch[:100] + "…") if len(ch) > 100 else ch
    return "(선택 시 상세 안내)"

def _intents_that_force_multi_candidate_when_ambiguous() -> frozenset[str]:
    """근거팩 2건 이상·selected_service_id 없음일 때 후보 목록을 강제할 intent."""
    return frozenset(
        {
            "서비스조회",
            "신청방법안내",
            "구비서류안내",
            "비용안내",
            "자격요건확인",
            "기타",
        }
    )

def _should_force_multi_candidate_list(parsed_request: ParsedUserRequest, item_count: int) -> bool:
    if item_count < 2:
        return False
    if (parsed_request.selected_service_id or "").strip():
        return False
    intent = (parsed_request.intent or "").strip()
    return intent in _intents_that_force_multi_candidate_when_ambiguous()

def should_present_multicandidate_selection(parsed_request: ParsedUserRequest, item_count: int) -> bool:
    """다후보 목록+번호 선택 UX를 케이스에 저장할지(manager.py와 동기)."""
    return _should_force_multi_candidate_list(parsed_request, item_count)

def _build_multi_candidate_list_answer(pack: EvidencePack) -> tuple[str, list[str]]:
    """근거팩 2건 이상·다중 후보: LLM이 단일 서비스만 골라 쓰는 오동작을 막기 위해 본문을 고정 생성."""
    reg = pack.subsidy_regional_items
    nat = pack.subsidy_nationwide_items
    if reg is not None and nat is not None:
        metro = (
            pack.parsed_request.region.metropolitan
            if pack.parsed_request and pack.parsed_request.region
            else None
        )
        place = _subsidy_region_place_label(metro)
        lines: list[str] = []
        ordered: list[str] = []
        n = 1
        if reg:
            lines.append(
                f"{place}에 거주하시는 고객님께서 받을 수 있는 지원은 다음과 같습니다."
            )
            for item in reg:
                name = " ".join(((item.service.name or "").strip()).split()) or f"서비스 {n}"
                brief = _candidate_brief_from_item(item)
                if not nat:
                    lines.append(f"{n}. {name} - {brief}")
                ordered.append(name)
                n += 1
        if nat:
            if reg:
                for item in nat:
                    name = " ".join(((item.service.name or "").strip()).split()) or f"서비스 {n}"
                    ordered.append(name)
                    n += 1
            else:
                if lines:
                    lines.append("")
                lines.append("지역과 무관하게 받을 수 있는 지원은 다음과 같습니다.")
                for item in nat:
                    name = " ".join(((item.service.name or "").strip()).split()) or f"서비스 {n}"
                    brief = _candidate_brief_from_item(item)
                    lines.append(f"{n}. {name} - {brief}")
                    ordered.append(name)
                    n += 1
        if reg and nat and lines:
            lines.append("")
        lines.append(
            "아래 후보 중 원하시는 서비스(번호 또는 이름)를 말씀해 주시면 "
            "구비서류, 신청 방법 등을 자세히 안내해 드리겠습니다."
        )
        return "\n".join(lines), ordered

    lines = ["검색된 서비스 후보입니다."]
    ordered = []
    for i, item in enumerate(pack.items, 1):
        name = " ".join(((item.service.name or "").strip()).split()) or f"서비스 {i}"
        brief = _candidate_brief_from_item(item)
        lines.append(f"{i}. {name} - {brief}")
        ordered.append(name)
    lines.append(
        "아래 후보 중 원하시는 서비스(번호 또는 이름)를 말씀해 주시면 "
        "구비서류, 신청 방법 등을 자세히 안내해 드리겠습니다."
    )
    return "\n".join(lines), ordered

def _format_one_evidence_item_lines(i: int, item: EvidenceItem) -> list[str]:
    """단일 EvidenceItem을 프롬프트용 줄 목록으로."""
    lines: list[str] = []
    s = item.service
    brief = _candidate_brief_from_item(item)

    lines.append(f"--- 서비스 {i}: {s.name} (id: {s.service_id}) ---")
    lines.append(f"  간략설명: {brief}")
    if s.docs_required:
        lines.append(f"  구비서류: {s.docs_required}")
    if s.channel:
        lines.append(f"  신청수단: {s.channel}")
    if s.target_desc and len((s.target_desc or "").strip()) > 80:
        lines.append(f"  상세: {(s.target_desc or '').strip()[:400]}...")
    elif s.target_desc:
        lines.append(f"  상세: {s.target_desc}")
    optional_lines = [
        ("요약명", s.service_summary),
        ("지원대상", s.support_target),
        ("자격요건", s.eligibility_requirements),
        ("선정기준", s.selection_criteria),
        ("신청방법", s.how_to_apply),
        ("신청기간", s.application_period),
        ("지원내용", s.service_content),
        ("문의", s.contact),
        ("수수료", s.fee),
        ("수수료상세", s.fee_detail),
        ("처리기간·보관", s.retention_period),
        ("접수/처리", s.processing),
        ("접수기관", s.receiving_agency),
        ("담당기관", s.managing_agency_name),
        ("담당부서", s.department_name),
        ("감독기관", s.supervising_agency_name),
        ("대상지역", s.service_target_region),
        ("안내페이지", s.guide_page_url),
        ("상세URL", s.detail_info_url),
        ("외부사이트", s.external_site_url),
        ("법적근거", s.legal_basis),
        ("사업목적", s.service_purpose),
        ("예외", s.exceptions),
        ("우선순위", s.precedence),
        ("중복수혜", s.duplicate_benefit_allowed),
        ("비대상서비스", s.incompatible_services),
        ("온라인발급", s.online_issuance_available),
        ("내부사업명", s.internal_project_name),
        ("발급물", s.issuance_output),
        ("사건분류", s.event_type),
        ("기한", s.due_date),
    ]
    for label, val in optional_lines:
        if val and str(val).strip():
            lines.append(f"  {label}: {str(val).strip()[:600]}{'...' if len(str(val)) > 600 else ''}")
    if item.why_matched:
        lines.append(f"  매칭근거: {item.why_matched}")
    lines.append("")
    return lines

def _format_evidence_for_prompt(pack: EvidencePack) -> str:
    """근거팩을 LLM이 읽기 쉬운 형식으로 변환. 후보별 서비스명·간략설명용·구비서류·신청수단 포함."""
    reg = pack.subsidy_regional_items
    nat = pack.subsidy_nationwide_items
    if reg is not None and nat is not None:
        lines: list[str] = []
        idx = 1
        if reg:
            lines.append("=== 거주 지역에 맞는 지원 후보 ===")
            for item in reg:
                lines.extend(_format_one_evidence_item_lines(idx, item))
                idx += 1
        if nat:
            lines.append("=== 지역과 무관하거나 전국 단위 지원 후보 ===")
            for item in nat:
                lines.extend(_format_one_evidence_item_lines(idx, item))
                idx += 1
        return "\n".join(lines) if lines else "(항목 없음)"

    lines = []
    for i, item in enumerate(pack.items, 1):
        lines.extend(_format_one_evidence_item_lines(i, item))
    return "\n".join(lines) if lines else "(항목 없음)"

def _norm_compact(s: str) -> str:
    return "".join((s or "").split()).lower()

def _match_label_to_item(label: str, items: list[EvidenceItem], used: set[int]) -> int | None:
    nl = _norm_compact(label)
    if not nl:
        return None
    for i, it in enumerate(items):
        if i in used:
            continue
        sid = _norm_compact(it.service.service_id or "")
        name = _norm_compact(it.service.name or "")
        summ = _norm_compact((it.service.service_summary or "")[:120])
        if nl == sid or (name and (nl in name or name in nl)) or (summ and nl in summ):
            return i
    return None

def _external_search_in_action_enabled() -> bool:
    return (os.getenv("EXTERNAL_SEARCH_IN_ACTION") or "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )

def _field_value_empty(val: Optional[str]) -> bool:
    return val is None or not str(val).strip()


def _primary_evidence_index(pack: EvidencePack, parsed: ParsedUserRequest) -> Optional[int]:
    items = pack.items
    if not items:
        return None
    if len(items) == 1:
        return 0
    sel = (parsed.selected_service_id or "").strip()
    if not sel:
        return None

    def norm(x: str) -> str:
        return "".join(x.split()).upper()

    ns = norm(sel)
    for i, it in enumerate(items):
        sid = (it.service.service_id or "").strip()
        if not sid:
            continue
        if norm(sid) == ns or sid.endswith(sel) or sel.endswith(sid):
            return i
    return None


def _intent_external_field_specs(intent: str, item_count: int) -> List[Tuple[str, str]]:
    """(ServiceRecord 속성명, external_search_tool field_name)."""
    i = (intent or "").strip()
    if i == "구비서류안내":
        return [("docs_required", "docs_required")]
    if i == "신청방법안내":
        return [
            ("how_to_apply", "how_to_apply"),
            ("channel", "application_channel"),
            ("receiving_agency", "receiving_agency"),
        ]
    if i == "자격요건확인":
        return [
            ("eligibility_requirements", "eligibility_requirements"),
            ("support_target", "support_target"),
            ("selection_criteria", "selection_criteria"),
        ]
    if i == "비용안내":
        return [("fee", "fee"), ("fee_detail", "fee_detail")]
    if i == "서비스조회" and item_count == 1:
        if (os.getenv("EXTERNAL_SEARCH_ON_SINGLE_DETAIL") or "1").strip().lower() in (
            "0",
            "false",
            "no",
            "off",
        ):
            return []
        return [
            ("eligibility_requirements", "eligibility_requirements"),
            ("how_to_apply", "how_to_apply"),
            ("docs_required", "docs_required"),
        ]
    return []


def _service_record_label_for_attr(attr: str) -> str:
    return {
        "docs_required": "구비서류",
        "how_to_apply": "신청방법",
        "channel": "신청수단",
        "receiving_agency": "접수기관",
        "eligibility_requirements": "자격요건",
        "support_target": "지원대상",
        "selection_criteria": "선정기준",
        "fee": "수수료",
        "fee_detail": "수수료상세",
    }.get(attr, attr)


def _collect_external_web_fills(
    pack: EvidencePack,
    parsed: ParsedUserRequest,
    user_input: str,
) -> Tuple[List[ExternalWebFill], List[str]]:
    """
    DB 근거팩은 수정하지 않고, 빈 필드만 웹 검색해 (라벨, 값, 출처 URL) 목록을 만든다.
    반환: (fills, 고유 source_url 목록)
    """
    if not _external_search_in_action_enabled():
        return [], []

    idx = _primary_evidence_index(pack, parsed)
    if idx is None:
        return [], []

    max_fields = int((os.getenv("EXTERNAL_SEARCH_MAX_FIELDS") or "3").strip() or "3")
    max_fields = max(1, min(max_fields, 8))

    specs = _intent_external_field_specs(parsed.intent or "", len(pack.items))
    if not specs:
        return [], []

    it = pack.items[idx]
    svc = it.service
    query_ctx = " ".join(
        x
        for x in [
            (parsed.user_request_summary or "").strip(),
            user_input.strip(),
            (parsed.service_keyword or "").strip(),
        ]
        if x
    )

    fills: List[ExternalWebFill] = []
    urls: List[str] = []
    used = 0
    for attr, search_field in specs:
        if used >= max_fields:
            break
        cur = getattr(svc, attr, None)
        if not _field_value_empty(cur):
            continue
        res = search_public_service_site(
            service_name=(svc.name or "").strip() or (svc.service_id or ""),
            field_name=search_field,
            query_context=query_ctx,
        )
        val = res.get("value")
        url = res.get("source_url")
        if not val or not url:
            continue
        u = str(url).strip()
        fills.append(
            ExternalWebFill(
                label_ko=_service_record_label_for_attr(attr),
                value=str(val).strip(),
                source_url=u,
            )
        )
        urls.append(u)
        used += 1

    if not fills:
        return [], []

    return fills, list(dict.fromkeys(urls))

def _format_external_web_appendix(fills: List[ExternalWebFill]) -> str:
    """답변 하단에 붙는 고정 형식(룰베이스). LLM이 쓰지 않음."""
    lines = [
        "---",
        "## 더 찾아본 내용",
        "",
        "아래는 위 안내만으로 부족해 **관련 공식 안내 페이지를 더 찾아** 정리한 **참고**입니다. "
        "위쪽은 등록된 행정·지원 정보를 바탕으로 한 안내이고, 여기에 적힌 내용은 **웹에서 가져온 요약**일 수 있어 "
        "**실제 신청·방문 전에는 링크의 공식 안내**를 꼭 확인해 주세요.",
        "",
    ]
    url_order: list[str] = []
    by_url: dict[str, List[ExternalWebFill]] = {}
    for f in fills:
        u = (f.source_url or "").strip()
        key = u if u else "(출처 없음)"
        if key not in by_url:
            by_url[key] = []
            url_order.append(key)
        by_url[key].append(f)
    for key in url_order:
        group = by_url[key]
        for g in group:
            lines.append(f"- **{g.label_ko}**")
            lines.append(f"  - 내용: {g.value}")
            lines.append("")
        if key != "(출처 없음)":
            lines.append(f"- **출처**: {key}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"

def _append_external_section_to_answer(answer_text: str, fills: List[ExternalWebFill]) -> str:
    if not fills:
        return answer_text
    appendix = _format_external_web_appendix(fills)
    base = (answer_text or "").rstrip()
    if base:
        return f"{base}\n\n{appendix}"
    return appendix.strip()

def compute_presented_service_ids(evidence_pack: EvidencePack, action_result: ActionResult) -> list[str]:
    """
    사용자에게 실제로 번호 매겨 보여 준 후보의 service_id 순서.
    ActionResult.ordered_services 표시명을 근거팩 항목과 매칭해 결정한다.
    """
    items = evidence_pack.items
    if not items:
        return []
    if len(items) == 1:
        return [items[0].service.service_id]

    labels = [str(s).strip() for s in (action_result.ordered_services or []) if s and str(s).strip()]
    if not labels:
        return [it.service.service_id for it in items]

    # 다후보 고정 목록(_build_multi_candidate_list_answer) 등: 표시명 1개당 근거팩 1건·순서 동일.
    # 이름 유사도 매칭이 어긋나면 presented_service_ids가 짧아져 웹 버튼이 줄어드므로, 개수가 맞으면 순서 고정.
    if len(labels) == len(items):
        return [it.service.service_id for it in items]

    ids: list[str] = []
    used: set[int] = set()
    for label in labels:
        idx = _match_label_to_item(label, items, used)
        if idx is None:
            continue
        used.add(idx)
        ids.append(items[idx].service.service_id)
    if labels and not ids:
        return []
    return ids

def _action_fn(inputs: dict) -> ActionResult:
    user_input: str = inputs["user_input"]
    parsed_request: ParsedUserRequest = inputs["parsed_request"]
    evidence_pack: EvidencePack = inputs["evidence_pack"]
    conversation_summary: str | None = inputs.get("conversation_summary")

    if is_complaint_detail_failed_pack(evidence_pack):
        return ActionResult(
            answer_text=(
                "민원 후보는 검색되었으나, DB에서 구비서류·신청 방법 등 **상세 본문**을 불러오지 못했습니다.\n"
                "연동 오류이거나 해당 레코드에 상세 필드가 없을 수 있습니다. 잠시 후 다시 시도하시거나, "
                "거주 지역 관할 주민센터(행정복지센터)로 문의해 주세요."
            ),
            ordered_services=[],
            used_external_sources=None,
            conversation_summary="COMPLAINT 상세 조회 실패로 목록 대신 DB 오류 안내만 제공함.",
            evidence_gaps=["근거팩 상세 필드(docs_required, channel 등): DB 미로드 또는 비어 있음"],
        )

    if not evidence_pack.items:
        followups = []
        if parsed_request.user_profile and parsed_request.user_profile.special_conditions:
            followups.append(
                f"특수조건({', '.join(parsed_request.user_profile.special_conditions)})"
            )
        if parsed_request.region and parsed_request.region.metropolitan:
            region_txt = parsed_request.region.metropolitan
            if parsed_request.region.district:
                region_txt += f" {parsed_request.region.district}"
            followups.append(f"지역({region_txt})")

        hint = (
            "조건을 조금 더 구체화해 다시 찾아보겠습니다. "
            "예: 대상 신분(현역/예비군/제대군인), 연령, 소득구간, 가구상태."
        )
        if followups:
            hint = f"현재 확인한 조건은 {', '.join(followups)} 입니다. " + hint

        return ActionResult(
            answer_text=(
                "현재 조건으로는 정확히 일치하는 서비스를 찾지 못했습니다.\n"
                f"{hint}"
            ),
            ordered_services=[],
            used_external_sources=None,
            conversation_summary="근거팩 후보가 0건이라 추가 조건 확인을 요청함.",
            evidence_gaps=["EvidencePack.items 비어 있음 — 인용 가능한 DB 필드 없음"],
        )

    external_fills: List[ExternalWebFill] = []
    external_source_urls: List[str] = []
    if not parsed_request.follow_up_needed:
        external_fills, external_source_urls = _collect_external_web_fills(
            evidence_pack, parsed_request, user_input
        )

    model = _build_model()
    parser = _build_parser()
    prompt = _build_prompt(parser)

    chain = prompt | model | parser

    # 근거팩 = DB만 (웹 보완 값은 넣지 않음). 본문은 DB 근거 기준으로 생성.
    evidence_formatted = _format_evidence_for_prompt(evidence_pack)
    item_count = len(evidence_pack.items)

    result: ActionResult = chain.invoke(
        {
            "user_input": user_input,
            "case": parsed_request.to_action_case_json_str(),
            "evidence_pack": evidence_formatted,
            "conversation_summary": conversation_summary,
            "item_count": str(item_count),
        },
    )

    if external_source_urls:
        merged = list(dict.fromkeys([*(result.used_external_sources or []), *external_source_urls]))
        result = result.model_copy(update={"used_external_sources": merged})

    if _should_force_multi_candidate_list(parsed_request, item_count):
        intent = (parsed_request.intent or "").strip()
        answer_text, ordered = _build_multi_candidate_list_answer(evidence_pack)
        if external_fills:
            answer_text = _append_external_section_to_answer(answer_text, external_fills)
        result = ActionResult(
            answer_text=answer_text,
            ordered_services=ordered,
            used_external_sources=list(
                dict.fromkeys([*(result.used_external_sources or []), *external_source_urls])
            )
            if (result.used_external_sources or external_source_urls)
            else None,
            conversation_summary=(result.conversation_summary or "").strip()
            or f"근거팩 후보 {item_count}건을 목록으로 안내함. (intent: {intent})",
            evidence_gaps=result.evidence_gaps,
        )
    elif external_fills:
        result = result.model_copy(
            update={
                "answer_text": _append_external_section_to_answer(result.answer_text or "", external_fills),
            }
        )

    return result

action_chain = RunnableLambda(_action_fn)
