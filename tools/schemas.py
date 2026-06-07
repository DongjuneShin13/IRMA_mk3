"""
Pydantic 스키마.

- ParsedUserRequest: Supervisor 출력 (사용자 발화 JSON).
- ServiceRecord: EvidencePack 항목의 서비스 본문. 민원/지원 detail CSV 컬럼(영문)을 반영.
"""

from __future__ import annotations

import json
import re
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


def infer_data_source_from_service_id(service_id: Optional[str]) -> Optional[str]:
    """
    service_id 문자열만으로 COMPLAINT vs SUBSIDY 후보를 추정한다.
    번호 선택 턴에 LLM이 data_source를 잘못 내더라도 상세 조회·후속 검색 라우팅을 맞추기 위함.
    """
    sid = (service_id or "").strip()
    if not sid:
        return None
    u = sid.upper()
    if u.startswith("SUBSIDY_"):
        return "SUBSIDY"
    if u.startswith("COMPLAINT_"):
        return "COMPLAINT"
    # 정부24·행안부 민원 서비스 코드 흔한 형태: 1741000-0001
    if re.match(r"^\d+-\d+", sid):
        return "COMPLAINT"
    return None


class Region(BaseModel):
    metropolitan: Optional[str] = None
    district: Optional[str] = None


class ParsedUserProfile(BaseModel):
    age: Optional[int] = None
    income_bracket: Optional[str] = None
    family_status: Optional[str] = None
    special_conditions: List[str] = Field(default_factory=list)


class SubsidyPersonaGates(BaseModel):
    """
    SUBSIDY 검색·재랭킹용. None이면 아직 재질문으로 확인 전.
    - registered_disability: True=등록 장애인 등 장애 관련 대상 해당, False=비해당(일반)
    - multicultural_family: True=다문화가구 등 해당, False=비해당
    """

    registered_disability: Optional[bool] = None
    multicultural_family: Optional[bool] = None


class ParsedUserRequest(BaseModel):
    """
    Supervisor 파싱 결과 / 사용자 발화 JSON (프롬프트 [출력 스키마]와 동일 + selected_service_id).

    data_source별 필수 (값은 공백 제외 비어 있지 않아야 함):
    - COMPLAINT: data_source, intent, service_keyword
    - SUBSIDY: data_source, intent, service_keyword, region.metropolitan

    service_keyword는 JSON에서 문자열 하나이며, Supervisor가 사용자 표현과 연관 업무명을 공백으로 이어 넣을 수 있다.

    follow_up_needed=true 인 경우(재질문 단계)에는 위 필수 검증을 적용하지 않는다.
    """

    model_config = ConfigDict(extra="ignore")

    # 아래 필드 순서 = to_json_dict() 출력 순서 (문서·API 응답과 동일하게 유지)
    data_source: Optional[str] = None
    intent: Optional[str] = None
    service_keyword: Optional[str] = None
    service_category: Optional[str] = None
    region: Optional[Region] = None
    user_profile: Optional[ParsedUserProfile] = None
    applicant_type: Optional[str] = None
    preferred_method: Optional[str] = None
    missing_fields: List[str] = Field(default_factory=list)
    follow_up_needed: bool = False
    follow_up_questions: List[str] = Field(default_factory=list)
    user_request_summary: Optional[str] = None
    raw_input: Optional[str] = None
    selected_service_id: Optional[str] = None  # 상세 조회용 (프롬프트 스키마에 포함)
    subsidy_persona: Optional[SubsidyPersonaGates] = None

    @staticmethod
    def _nonempty(value: Optional[str]) -> bool:
        return bool(value is not None and str(value).strip())

    @model_validator(mode="after")
    def _validate_required_fields_by_data_source(self) -> "ParsedUserRequest":
        if self.follow_up_needed:
            return self
        ds = (self.data_source or "").strip().upper()
        if ds == "COMPLAINT":
            missing: List[str] = []
            if not self._nonempty(self.data_source):
                missing.append("data_source")
            if not self._nonempty(self.intent):
                missing.append("intent")
            if not self._nonempty(self.service_keyword):
                missing.append("service_keyword")
            if missing:
                raise ValueError(
                    f"COMPLAINT일 때 필수 필드: data_source, intent, service_keyword — 누락/공백: {missing}"
                )
        elif ds == "SUBSIDY":
            missing_s: List[str] = []
            if not self._nonempty(self.data_source):
                missing_s.append("data_source")
            if not self._nonempty(self.intent):
                missing_s.append("intent")
            if not self._nonempty(self.service_keyword):
                missing_s.append("service_keyword")
            metro = self.region.metropolitan if self.region is not None else None
            if not self._nonempty(metro):
                missing_s.append("region.metropolitan")
            if missing_s:
                raise ValueError(
                    f"SUBSIDY일 때 필수 필드: data_source, intent, service_keyword, region.metropolitan "
                    f"— 누락/공백: {missing_s}"
                )
        return self

    def to_json_dict(self) -> dict[str, Any]:
        """
        API/로그/프롬프트용: region·user_profile이 비어 있어도 객체 형태로 고정하고,
        키 순서를 [출력 스키마] JSON과 맞춘 dict를 반환한다.
        """
        if self.region is None:
            region_obj: dict[str, Any] = {"metropolitan": None, "district": None}
        else:
            region_obj = self.region.model_dump(mode="json")

        if self.user_profile is None:
            profile_obj: dict[str, Any] = {
                "age": None,
                "income_bracket": None,
                "family_status": None,
                "special_conditions": [],
            }
        else:
            profile_obj = self.user_profile.model_dump(mode="json")

        return {
            "data_source": self.data_source,
            "intent": self.intent,
            "service_keyword": self.service_keyword,
            "service_category": self.service_category,
            "region": region_obj,
            "user_profile": profile_obj,
            "applicant_type": self.applicant_type,
            "preferred_method": self.preferred_method,
            "missing_fields": list(self.missing_fields),
            "follow_up_needed": self.follow_up_needed,
            "follow_up_questions": list(self.follow_up_questions),
            "user_request_summary": self.user_request_summary,
            "raw_input": self.raw_input,
            "selected_service_id": self.selected_service_id,
            "subsidy_persona": self.subsidy_persona.model_dump(mode="json")
            if self.subsidy_persona is not None
            else {"registered_disability": None, "multicultural_family": None},
        }

    def to_json_str(self, *, indent: Optional[int] = 2) -> str:
        """UTF-8 한글 유지, 기본 들여쓰기 2."""
        return json.dumps(self.to_json_dict(), ensure_ascii=False, indent=indent)

    def to_action_case_dict(self) -> dict[str, Any]:
        """
        Action Agent 프롬프트 `케이스:` 블록에 넣는 dict.

        아래 두 키는 **항상 존재**한다 (값이 없으면 JSON null).
        - intent: 서비스조회 | 신청방법안내 | 구비서류안내 | 자격요건확인 | 비용안내 | 기타 | null
        - preferred_method: 방문 | 인터넷 | 우편 | 무인발급기 | null

        Action이 의도·희망 신청 방식을 빠르게 읽도록 data_source 직후에 둔다.
        """
        d = self.to_json_dict()
        return {
            "data_source": d["data_source"],
            "intent": d["intent"],
            "preferred_method": d["preferred_method"],
            "service_keyword": d["service_keyword"],
            "service_category": d["service_category"],
            "region": d["region"],
            "user_profile": d["user_profile"],
            "applicant_type": d["applicant_type"],
            "missing_fields": d["missing_fields"],
            "follow_up_needed": d["follow_up_needed"],
            "follow_up_questions": d["follow_up_questions"],
            "user_request_summary": d["user_request_summary"],
            "raw_input": d["raw_input"],
            "selected_service_id": d["selected_service_id"],
            "subsidy_persona": d["subsidy_persona"],
        }

    def to_action_case_json_str(self, *, indent: int = 2) -> str:
        """Action용 케이스를 JSON 문자열로 (프롬프트 삽입용)."""
        return json.dumps(self.to_action_case_dict(), ensure_ascii=False, indent=indent)


class UserProfile(BaseModel):
    age: Optional[int] = None
    region: Optional[str] = None
    family_status: Optional[str] = None
    income_bracket: Optional[str] = None


class Case(BaseModel):
    case_id: Optional[str] = None
    case_type: str
    event_type: str
    user_profile: UserProfile
    constraints: Optional[str] = None
    raw_history: Optional[str] = None


class ServiceRecord(BaseModel):
    """
    EvidencePack의 서비스 레코드.

    - docs_required / channel / target_desc: 기존 코드·DB 한글 컬럼과 호환 (구비서류, 신청수단, 검색용_통합텍스트).
    - complaint_detail_head.csv / subsidy_detail_head.csv 영문 컬럼명은 아래 optional 필드에 매핑.
    """

    model_config = ConfigDict(extra="ignore")

    service_id: str
    name: str
    data_source: Optional[str] = None  # COMPLAINT | SUBSIDY

    # --- 공통·레거시 (검색/요약용) ---
    event_type: Optional[str] = None
    target_desc: Optional[str] = None  # 검색용_통합텍스트 등
    search_text: Optional[str] = None  # 민원: complaint_index·detail 통합 마크다운(업무 설명 추출용)
    due_date: Optional[str] = None
    docs_required: Optional[str] = None  # required_documents / 구비서류
    channel: Optional[str] = None  # application_channel / 신청수단
    exceptions: Optional[str] = None
    precedence: Optional[str] = None

    # --- complaint_detail (CSV) ---
    issuance_output: Optional[str] = None
    managing_agency_name: Optional[str] = None
    department_name: Optional[str] = None
    guide_page_url: Optional[str] = None
    fee: Optional[str] = None
    retention_period: Optional[str] = None
    legal_basis: Optional[str] = None
    contact: Optional[str] = None
    processing: Optional[str] = None
    fee_detail: Optional[str] = None

    # --- subsidy_detail (CSV); complaint과 겹치는 이름은 위 필드 공유 ---
    service_purpose: Optional[str] = None
    receiving_agency: Optional[str] = None
    service_summary: Optional[str] = None
    managing_agency_type: Optional[str] = None
    eligibility_requirements: Optional[str] = None
    application_period: Optional[str] = None
    external_site_url: Optional[str] = None
    support_target: Optional[str] = None
    supervising_agency_name: Optional[str] = None
    detail_info_url: Optional[str] = None
    duplicate_benefit_allowed: Optional[str] = None
    internal_project_name: Optional[str] = None
    incompatible_services: Optional[str] = None
    service_target_region: Optional[str] = None
    how_to_apply: Optional[str] = None
    service_content: Optional[str] = None
    online_issuance_available: Optional[str] = None
    selection_criteria: Optional[str] = None


# NLPMappingTool row dict 키 → ServiceRecord 필드 (영문 컬럼·한글 컬럼 병행)
_SERVICE_ROW_KEY_MAP: dict[str, str] = {
    "required_documents": "docs_required",
    "구비서류": "docs_required",
    "application_channel": "channel",
    "신청수단": "channel",
    "검색용_통합텍스트": "target_desc",
    "target_desc": "target_desc",
    "service_summary": "service_summary",
    "서비스명": "name",
    "service_name": "name",
}

# DB 한글 컬럼명 → ServiceRecord (CSV 영문 필드와 동일 의미)
_SERVICE_KO_EXTRA: dict[str, str] = {
    "광역": "service_target_region",
    "자격요건": "eligibility_requirements",
    "신청방법": "how_to_apply",
    "접수_처리": "processing",
    "접수 처리": "processing",
    "지원내용": "service_content",
    "사업목적": "service_purpose",
    "수수료": "fee",
    "수수료내역": "fee_detail",
    "법적근거": "legal_basis",
    "문의": "contact",
    "처리기간": "retention_period",
    "보관기간": "retention_period",
    "발급물": "issuance_output",
}


def _normalize_service_display_name(record: ServiceRecord) -> ServiceRecord:
    """
    name이 비었거나 service_id·SUBSIDY_n 형태만 있을 때 service_summary 등에서 표시용 명칭을 채움.
    """
    sid = (record.service_id or "").strip()
    name = (record.name or "").strip()
    if not sid:
        return record
    looks_like_raw_id = (
        not name
        or name == sid
        or bool(re.fullmatch(r"(SUBSIDY|COMPLAINT)_\d+", name))
    )
    if not looks_like_raw_id:
        return record
    for cand in (record.service_summary, record.support_target, record.target_desc):
        if cand and str(cand).strip():
            line = str(cand).strip().split("\n")[0].strip()
            line = line.lstrip("○•·-\u2022 ").strip()
            if line and len(line) > 2 and line != sid:
                return record.model_copy(update={"name": line[:500]})
    return record


def service_record_from_row(row: dict[str, Any], *, data_source: Optional[str] = None) -> ServiceRecord:
    """
    NLPMappingTool 내부 row dict를 ServiceRecord로 변환.

    - key / id → service_id
    - 알 수 없는 키는 ServiceRecord 필드명과 같을 때만 채움
    """
    sid = row.get("key")
    if sid is None:
        sid = row.get("id")
    service_id = str(sid) if sid is not None else ""

    name_val = row.get("서비스명") or row.get("service_name") or row.get("name") or service_id
    ds: Optional[str] = None
    if data_source in ("COMPLAINT", "SUBSIDY"):
        ds = data_source
    elif row.get("category") == "complaint":
        ds = "COMPLAINT"
    elif row.get("category") == "subsidy":
        ds = "SUBSIDY"

    payload: dict[str, Any] = {
        "service_id": service_id,
        "name": str(name_val),
        "data_source": ds,
    }

    for raw_key, field_name in _SERVICE_ROW_KEY_MAP.items():
        if raw_key in row and row[raw_key] is not None:
            payload[field_name] = row[raw_key]

    for ko_key, field_name in _SERVICE_KO_EXTRA.items():
        if ko_key in row and row[ko_key] is not None:
            payload[field_name] = row[ko_key]

    # ServiceRecord에 정의된 필드명과 동일한 키는 그대로 전달 (CSV/REST 영문 컬럼)
    known = set(ServiceRecord.model_fields.keys())
    for k, v in row.items():
        if k in ("key", "id", "category", "similarity", "match_reason"):
            continue
        if k in _SERVICE_ROW_KEY_MAP or k in _SERVICE_KO_EXTRA:
            continue
        if k in known and v is not None and k not in payload:
            payload[k] = v

    rec = ServiceRecord.model_validate(payload)
    return _normalize_service_display_name(rec)


class EvidenceItem(BaseModel):
    service: ServiceRecord
    why_matched: Optional[str] = None
    summary: Optional[str] = None


class EvidencePack(BaseModel):
    """
    Knowledge 반환. `parsed_request`는 이번 검색에 사용된 요청 스냅샷(Supervisor JSON과 동형).

    SUBSIDY 이중 지역 검색 시 `subsidy_regional_items`·`subsidy_nationwide_items`에 구간별 후보가 채워지며,
    `items`는 두 목록을 이은 순서와 동일하다.
    """

    model_config = ConfigDict(extra="ignore")

    parsed_request: Optional[ParsedUserRequest] = None
    items: List[EvidenceItem] = Field(default_factory=list)
    mapping_summary: Optional[str] = None
    subsidy_regional_items: Optional[List[EvidenceItem]] = None
    subsidy_nationwide_items: Optional[List[EvidenceItem]] = None

    def to_json_dict(self) -> dict[str, Any]:
        """parsed_request + items + mapping_summary 한 번에 (API/로그용)."""
        d: dict[str, Any] = {
            "parsed_request": self.parsed_request.to_json_dict() if self.parsed_request else None,
            "items": [item.model_dump(mode="json") for item in self.items],
            "mapping_summary": self.mapping_summary,
        }
        if self.subsidy_regional_items is not None:
            d["subsidy_regional_items"] = [
                item.model_dump(mode="json") for item in self.subsidy_regional_items
            ]
        if self.subsidy_nationwide_items is not None:
            d["subsidy_nationwide_items"] = [
                item.model_dump(mode="json") for item in self.subsidy_nationwide_items
            ]
        return d

    def to_json_str(self, *, indent: Optional[int] = 2) -> str:
        return json.dumps(self.to_json_dict(), ensure_ascii=False, indent=indent)


class ActionResult(BaseModel):
    answer_text: str
    ordered_services: List[str]
    used_external_sources: Optional[List[str]] = None
    conversation_summary: Optional[str] = None
    #: 근거팩(ServiceRecord)에 없거나 비어 있어 본문(단계·체크리스트)에 DB 근거로 넣지 못한 항목
    evidence_gaps: Optional[List[str]] = None
