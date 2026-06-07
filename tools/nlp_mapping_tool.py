"""
NLP Mapping Tool.

사용자 발화 파싱 결과(ParsedUserRequest)를 기반으로 Supabase에서 관련 서비스를 검색하고
EvidencePack 형태로 반환한다. 시맨틱 검색(match_services RPC) + 지역 필터링(SUBSIDY) 지원.

NLPMappingTool(config) 에서 config["ranking_weights"] 로 재랭킹 정수 가중치를 덮어쓸 수 있다.
기본값은 DEFAULT_RANKING_WEIGHTS (training/default_ranking_weights.json 참고).
민원(COMPLAINT) 데이터는 지역 컬럼이 비어 있는 경우가 많아, 검색·재랭킹에는 사용자 지역을 쓰지 않고 전국 단위로 매칭한다.

환경변수 IRMA_DEBUG_DB=1 이면 Supabase 본테이블 조회 단계를 stderr에 [DB trace] 로 남긴다.
민원: complaint_index·complaint_detail 의 DB key 는 CSV 기준 `COMPLAINT_…` 접두 포함. 조회 시 접두 제거형과 원본형 둘 다 시도한다.
(match_services 벡터 RPC는 complaint_detail 스키마와 맞지 않아 민원은 텍스트 인덱스만 사용.)
레거시 스키마만 IRMA_COMPLAINT_LOOKUP_COLUMNS(쉼표 구분)로 보조 컬럼 in_ 를 추가할 수 있다.
"""

from __future__ import annotations

import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from dotenv import load_dotenv
from openai import OpenAI
from postgrest import SyncPostgrestClient

from .schemas import (
    Case,
    EvidenceItem,
    EvidencePack,
    ParsedUserProfile,
    ParsedUserRequest,
    Region,
    service_record_from_row,
)

load_dotenv()

# 재랭킹·필터에 쓰는 정수 가중치. config["ranking_weights"]로 일부만 덮어쓸 수 있다 (training/ 튜닝용).
DEFAULT_RANKING_WEIGHTS: Dict[str, int] = {
    "query_subsidy_name_in_query": 30,
    "query_subsidy_query_in_name": 24,
    "query_complaint_skw_in_name": 22,
    "query_complaint_skc_in_name": 18,
    "query_term_in_name": 8,
    "query_term_in_blob": 3,
    "special_military_hit": 18,
    "special_military_miss": -8,
    "special_military_penalty_unit": 4,
    "special_military_penalty_cap": 12,
    "special_youth_hit": 14,
    "special_youth_miss": -6,
    "special_youth_penalty_unit": 5,
    "special_youth_penalty_cap": 14,
    "region_district_hit": 15,
    "region_metro_hit": 12,
    "region_seoul_pair_bonus": 10,
    "region_empty_blob_bonus": 4,
    "region_national_marker_bonus": 5,
    "region_target_region_generic_bonus": 2,
    "region_seoul_other_locality_penalty": -22,
    "filter_threshold_default": -12,
    "filter_threshold_with_special": -8,
}


def merge_ranking_weights(config_fragment: Optional[dict]) -> Dict[str, int]:
    """DEFAULT_RANKING_WEIGHTS 위에 config_fragment['ranking_weights'] 병합."""
    out = dict(DEFAULT_RANKING_WEIGHTS)
    if not config_fragment:
        return out
    raw = config_fragment.get("ranking_weights")
    if not isinstance(raw, dict):
        return out
    for k, v in raw.items():
        if k not in out:
            continue
        try:
            out[k] = int(v)
        except (TypeError, ValueError):
            continue
    return out


class NLPMappingTool:
    _MILITARY_TERMS = (
        "군인",
        "군복무",
        "현역",
        "장병",
        "병사",
        "간부",
        "국방",
        "복무",
        "제대군인",
        "예비군",
    )
    _NON_MILITARY_EXCLUSIVE_HINTS = (
        "등록장애인",
        "장애인가구",
        "출산가구",
        "아동복지시설",
        "보호아동",
        "북한이탈주민",
        "고등학교 재학생",
    )
    _SPECIAL_CONDITION_EXPANSION: Dict[str, List[str]] = {
        "군인": ["장병", "군복무", "현역", "제대군인", "국방"],
        "청년": ["청년정책", "청년지원", "미취업청년"],
        "등록장애인": ["장애인", "장애인가구", "장애자격"],
        "북한이탈주민": ["탈북민", "정착지원", "하나센터"],
        "임산부": ["출산", "임신", "양육비", "출산축하금"],
    }
    _YOUTH_TERMS = ("청년", "20대", "19세", "39세", "미취업청년", "청년정책")
    _YOUTH_EXCLUSIVE_HINTS = (
        "아동",
        "영유아",
        "보육료",
        "장애학생",
        "장애대학생",
        "다문화가족",
        "고등학생",
        "초중고",
    )

    # COMPLAINT 검색 품질을 좌우하는 불용어/동의어 (문서명 구분력 강화용)
    _COMPLAINT_STOPWORDS = {
        "발급",
        "신청",
        "방법",
        "어디서",
        "어디",
        "가능",
        "가능한가",
        "온라인",
        "인터넷",
        "바로",
        "급하게",
        "제출",
        "필요",
        "해주세요",
        "알려줘",
        "알려주세요",
        "수수료",
        "비용",
        "되나요",
        "되요",
        "되냐",
        "떼",
        "떼나요",
        "떼요",
        "떼려면",
        "뽑",
        "뽑나요",
        "뽑아",
        "뽑으려면",
        "확인",
        "증명",
        "서류",
    }
    _COMPLAINT_SYNONYMS: Dict[str, List[str]] = {
        "등본": ["주민등록등본", "주민등록표등본"],
        "초본": ["주민등록초본", "주민등록표초본"],
        "건물대장": ["건축물대장"],
        "토지대장": ["토지대장등본"],
        "임야대장": ["임야대장열람", "임야대장등본"],
        "지적도": ["지적도등본"],
        "임야도": ["임야도면", "임야도출력"],
        "재학증명서": ["재학증명"],
        "졸업증명서": ["졸업증명", "졸업예정증명서", "졸업예정증명"],
        "성적증명서": ["성적증명"],
        "납세증명서": ["완납증명서", "체납없음", "체납없다는"],
        "병적증명서": ["군복무확인서", "병역사항증명서", "병역증명서"],
        "예방접종증명서": ["백신기록", "접종기록", "예방접종확인서"],
        "전입신고": ["주소옮기기", "주소변경", "주소이전"],
    }
    # complaint_index ILIKE 에 쓰면 거의 모든 행과 매칭되는 일반어 (요약문의 "민원·처리·지역" 등)
    _COMPLAINT_INDEX_ILIKE_NOISE = frozenset(
        {
            "민원",
            "민원인",
            "처리",
            "신청",
            "발급",
            "안내",
            "서비스",
            "접수",
            "확인",
            "가능",
            "관련",
            "및",
            "또는",
            "위한",
            "대한",
            "경우",
            "필요",
            "요청",
            "도와줘",
            "알려줘",
            "알려주세요",
            "해주세요",
            "상태",
            "방법",
            "어떻게",
            "문의",
            "거주",
            "지역",
            "신고",
            "등록",
            "변경",
            "증명",
        }
    )
    _SUBSIDY_STOPWORDS = {
        "지원",
        "서비스",
        "신청",
        "방법",
        "어떻게",
        "가능",
        "가능한가요",
        "알려줘",
        "알려주세요",
        "문의",
        "대해",
        "관련",
        "제도",
        "있는지",
        "받을",
        "수",
        "있나요",
        "해주세요",
        "같이",
    }

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        toks = [
            t
            for t in re.split(r"[\s,;:/()\[\]{}\"'<>]+", (text or "").strip())
            if t and len(t) >= 2
        ]
        return toks

    def _complaint_query_terms(self, query: str) -> List[str]:
        toks = self._tokenize(query)
        out: List[str] = []
        for t in toks:
            if t in self._COMPLAINT_STOPWORDS:
                continue
            out.append(t)
            if t in self._COMPLAINT_SYNONYMS:
                out.extend(self._COMPLAINT_SYNONYMS[t])
        # 너무 일반적인 단어만 남는 경우 대비: 원본 토큰 일부도 유지
        if not out:
            out = toks[:]
        return list(dict.fromkeys(out))[:12]

    def _complaint_index_search_tokens(
        self, query: str, request: ParsedUserRequest
    ) -> List[str]:
        """complaint_index ILIKE 용: service_keyword는 단어 단위 우선, 요약 속 일반어는 제외."""
        kw = (request.service_keyword or "").strip()
        ordered: List[str] = []
        if kw:
            # 원구문 전체 의존을 줄이기 위해 단어/토큰 단위로 우선 투입
            for t in self._tokenize(kw):
                if t and t not in ordered:
                    ordered.append(t)
        for t in self._complaint_query_terms(query):
            if t in self._COMPLAINT_INDEX_ILIKE_NOISE:
                continue
            if t not in ordered:
                ordered.append(t)
        if not ordered:
            fb = self._complaint_query_terms(query)[:10]
            return fb if fb else self._tokenize(query)[:10]
        return ordered[:12]

    def _complaint_keyword_words(self, request: ParsedUserRequest) -> List[str]:
        """
        service_keyword를 **단어 단위**로 분해한 목록.
        complaint_index.search_text(통합 텍스트)에서 겹치는 단어 수가 많을수록 강하게 가산하는 용도.
        """
        kw = (request.service_keyword or "").strip()
        if not kw:
            return []
        words: List[str] = []
        for t in self._tokenize(kw):
            if not t:
                continue
            if t in self._COMPLAINT_INDEX_ILIKE_NOISE:
                continue
            if t not in words:
                words.append(t)
        return words[:10]

    @staticmethod
    def _complaint_overlap_exp_bonus(overlap_count: int) -> int:
        """
        겹치는 단어 수가 늘수록 높은 보너스(완만한 곡선 + 상한).
        과도한 쏠림을 막기 위해 지수 대신 제곱 기반으로 완만하게 올린다.
        """
        if overlap_count <= 0:
            return 0
        # 1->10, 2->40, 3->90, 4->160... (캡으로 폭주 방지)
        raw = 10 * (overlap_count ** 2)
        return min(int(raw), 120)

    def _query_match_score(
        self,
        row: Dict[str, Any],
        query: str,
        source_type: str,
        request: Optional[ParsedUserRequest] = None,
    ) -> int:
        """
        쿼리-서비스 텍스트 매칭 점수.
        - COMPLAINT: 서비스명 매칭을 강하게, search_text는 보조
        - SUBSIDY: summary/target/eligibility/content에 골고루
        """
        q = (query or "").strip()
        if not q:
            return 0
        if source_type == "COMPLAINT":
            if request is not None:
                terms = self._complaint_index_search_tokens(q, request)
            else:
                terms = self._complaint_query_terms(q)
        else:
            terms = [t for t in self._tokenize(q) if t not in self._SUBSIDY_STOPWORDS][:12]
            if not terms:
                terms = self._tokenize(q)[:12]

        name = str(row.get("서비스명") or row.get("service_summary") or row.get("service_name") or row.get("name") or "")
        blob = self._search_text_blob(row)
        score = 0
        query_compact = re.sub(r"\s+", "", q)
        name_compact = re.sub(r"\s+", "", name)

        # 직접명 질의(또는 이에 준하는 문장)에서 top1 승격을 위한 강한 신호
        rw = self._ranking_weights
        if source_type == "SUBSIDY" and query_compact and name_compact:
            if name_compact in query_compact:
                score += rw["query_subsidy_name_in_query"]
            elif query_compact in name_compact and len(query_compact) >= 6:
                score += rw["query_subsidy_query_in_name"]

        if source_type == "COMPLAINT" and request is not None:
            skw = (request.service_keyword or "").strip()
            if skw:
                if skw in name:
                    score += rw["query_complaint_skw_in_name"]
                skc = re.sub(r"\s+", "", skw)
                nc = re.sub(r"\s+", "", name)
                if skc and skc in nc:
                    score += rw["query_complaint_skc_in_name"]

        for t in terms:
            if t and t in name:
                score += rw["query_term_in_name"]
            elif t and t in blob:
                score += rw["query_term_in_blob"]
        return score

    # subsidy_persona: 서비스 **표시명**에 특정 키워드가 있으면 후보에서 **행 전체 제외** (가점/감점 아님)
    _SUBSIDY_NAME_DISABILITY_PROGRAM_MARKERS = (
        "등록장애인",
        "장애인가구",
        "장애인가정",
        "장애인 대상",
        "장애인을 위한",
        "장애인을위한",
        "장애인에게",
        "장애인의",
        "여성장애인",
        "장애인·",
        "장애수당",
        "장애인연금",
        "장애인 활동",
        "장애인일자리",
        "장애인 지원",
        "장애아동",
        "장애학생",
        "장애인복지",
        "중증장애인",
        "부가 장애인",
        "부가장애인",
    )
    _SUBSIDY_NAME_MULTICULTURAL_PROGRAM_MARKERS = (
        "다문화가족",
        "다문화 가족",
        "다문화 가정",
        "다문화가구",
        "다문화자녀",
        "다문화 자녀",
        "다문화가정",
    )
    _SUBSIDY_NAME_NON_DISABILITY_ONLY_MARKERS = (
        "비장애인만",
        "비장애인 한정",
        "비장애인대상",
        "일반가구 한정",
        "일반 가구 한정",
    )

    def _subsidy_row_title_for_persona_filter(self, row: Dict[str, Any]) -> str:
        """페르소나 제외 판단은 긴 본문이 아니라 짧은 서비스 표시명 위주."""
        parts = [
            row.get("서비스명"),
            row.get("service_name"),
            row.get("name"),
        ]
        s = " ".join(str(p) for p in parts if p)
        if s.strip():
            return s
        ss = row.get("service_summary")
        if ss and str(ss).strip():
            return str(ss).strip()[:120]
        return ""

    def _title_compact_has_disability_household_signal(self, compact: str) -> bool:
        """'장애인'이 들어가되 '비장애인'에 속한 것만 제외 (비등록장애인 등은 별도 문맥에서 처리)."""
        i = 0
        while True:
            j = compact.find("장애인", i)
            if j < 0:
                return False
            if j > 0 and compact[j - 1] == "비":
                i = j + len("장애인")
                continue
            return True

    def _title_suggests_disability_program(self, title: str) -> bool:
        t = (title or "").strip()
        if not t:
            return False
        compact = re.sub(r"\s+", "", t)
        if any(m in t for m in self._SUBSIDY_NAME_DISABILITY_PROGRAM_MARKERS):
            return True
        if "비등록장애인" in compact:
            return False
        return self._title_compact_has_disability_household_signal(compact)

    def _title_suggests_multicultural_program(self, title: str) -> bool:
        t = (title or "").strip()
        if not t:
            return False
        return any(m in t for m in self._SUBSIDY_NAME_MULTICULTURAL_PROGRAM_MARKERS)

    def _title_suggests_non_disability_only_program(self, title: str) -> bool:
        t = (title or "").strip()
        if not t:
            return False
        return any(m in t for m in self._SUBSIDY_NAME_NON_DISABILITY_ONLY_MARKERS)

    def _row_excluded_by_subsidy_persona(self, row: Dict[str, Any], request: ParsedUserRequest) -> bool:
        """SUBSIDY + subsidy_persona 확정 시, 표시명 키워드 불일치 행은 후보에서 제거."""
        if (request.data_source or "").strip().upper() != "SUBSIDY":
            return False
        sp = request.subsidy_persona
        if sp is None:
            return False
        title = self._subsidy_row_title_for_persona_filter(row)
        if not title.strip():
            return False

        if sp.registered_disability is False and self._title_suggests_disability_program(title):
            return True
        if sp.registered_disability is True and self._title_suggests_non_disability_only_program(title):
            return True
        if sp.multicultural_family is False and self._title_suggests_multicultural_program(title):
            return True
        return False

    def _filter_rows_by_subsidy_persona(
        self, rows: List[Dict[str, Any]], request: ParsedUserRequest
    ) -> List[Dict[str, Any]]:
        if not rows:
            return rows
        if (request.data_source or "").strip().upper() != "SUBSIDY":
            return rows
        sp = request.subsidy_persona
        if sp is None:
            return rows
        if sp.registered_disability is None and sp.multicultural_family is None:
            return rows
        return [r for r in rows if not self._row_excluded_by_subsidy_persona(r, request)]

    @staticmethod
    def _normalize_service_key(key: Any, source_type: str) -> str:
        """
        service_id(key) 표준화.
        - COMPLAINT: complaint_index가 'COMPLAINT_1660000-0033' 형태를 반환할 수 있어 prefix 제거
        - SUBSIDY: 그대로 사용
        """
        s = str(key or "").strip()
        if not s:
            return ""
        if source_type == "COMPLAINT" and s.startswith("COMPLAINT_"):
            return s[len("COMPLAINT_") :]
        return s

    @staticmethod
    def _complaint_row_key_lookup_variants(key_fragment: str) -> List[str]:
        """
        complaint_index / complaint_detail 의 실제 PK는 CSV 기준 'COMPLAINT_…' 접두가 붙음.
        앱 내부는 _normalize_service_key 로 접두를 뗀 값을 쓰므로, Supabase in_/eq 에는 두 형태 모두 넣는다.
        """
        s = str(key_fragment or "").strip()
        if not s:
            return []
        variants = [s]
        if s.startswith("COMPLAINT_"):
            rest = s[len("COMPLAINT_") :]
            if rest:
                variants.append(rest)
        else:
            variants.append(f"COMPLAINT_{s}")
        return list(dict.fromkeys(variants))

    @staticmethod
    def _complaint_service_title_from_search_text(text: Optional[str]) -> Optional[str]:
        """
        complaint_index.search_text 마크다운 형식에서 '### 서비스명' 다음 줄의 '- …' 본문을 추출.
        """
        if not text or not str(text).strip():
            return None
        m = re.search(
            r"###\s*서비스명\s*(?:\r?\n)\s*-\s*(.+?)(?:\r?\n|$)",
            str(text),
            flags=re.MULTILINE | re.DOTALL,
        )
        if not m:
            return None
        line = (m.group(1) or "").strip()
        if not line:
            return None
        line = line.split("\n")[0].strip()
        return line or None

    def __init__(
        self,
        supabase_url: Optional[str] = None,
        supabase_key: Optional[str] = None,
        config: Optional[dict] = None,
    ) -> None:
        self.config = config or {}
        self._ranking_weights = merge_ranking_weights(self.config)
        self.supabase = self._get_supabase_client(supabase_url, supabase_key)
        self.openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        self._config = {
            "COMPLAINT": {
                "table": "complaint_detail",
                "pk": "key",
                "category": "complaint",
                "fields": {
                    "구비서류": "required_documents",
                    "신청수단": "application_channel",
                    "접수_처리": "processing",
                    "접수/처리": "processing",
                },
            },
            "SUBSIDY": {
                "table": "subsidy_detail",
                "pk": "key",
                "category": "subsidy",
                "fields": {"자격요건": "eligibility_requirements", "신청방법": "how_to_apply"},
            },
        }

    def _db_trace(self, msg: str, **kwargs: Any) -> None:
        """IRMA_DEBUG_DB=1 일 때만 stderr에 단계 로그 (stdout JSON 로그와 분리)."""
        v = (os.environ.get("IRMA_DEBUG_DB") or "").strip().lower()
        if v not in ("1", "true", "yes", "on"):
            return
        suffix = f" | {json.dumps(kwargs, ensure_ascii=False)}" if kwargs else ""
        sys.stderr.write(f"[DB trace] {msg}{suffix}\n")
        sys.stderr.flush()

    def _map_db_pk_to_input_key(
        self,
        sid: Any,
        id_list_norm: List[str],
        source_type: str,
    ) -> Optional[str]:
        """본 테이블 pk 값을 텍스트 인덱스에서 쓰인 입력 key(id_list_norm 원소) 하나로 매핑."""
        if sid is None:
            return None
        s_raw = str(sid).strip()
        n_sid = self._normalize_service_key(s_raw, source_type)
        for cand in id_list_norm:
            c = str(cand).strip()
            if self._normalize_service_key(c, source_type) == n_sid or c == s_raw:
                return cand
        try:
            if isinstance(sid, bool):
                return None
            sid_i = int(sid) if isinstance(sid, (int, float)) else int(s_raw)
            for cand in id_list_norm:
                cs = str(cand).strip()
                if cs.isdigit() and int(cs) == sid_i:
                    return cand
        except (ValueError, TypeError):
            pass
        return None

    @staticmethod
    def _region_text_blob(row: Dict[str, Any]) -> str:
        """지역 판별용 텍스트 (한글 광역 + subsidy_detail 영문 컬럼)."""
        parts = [
            row.get("광역"),
            row.get("service_target_region"),
            row.get("managing_agency_name"),
            row.get("supervising_agency_name"),
            row.get("support_target"),
            row.get("service_summary"),
        ]
        return " ".join(str(p) for p in parts if p)

    @staticmethod
    def _search_text_blob(row: Dict[str, Any]) -> str:
        """키워드/조건 적합도 판단용 텍스트."""
        parts = [
            row.get("name"),
            row.get("service_summary"),
            row.get("support_target"),
            row.get("eligibility_requirements"),
            row.get("service_content"),
            row.get("search_text"),
            row.get("target_desc"),
        ]
        return " ".join(str(p) for p in parts if p)

    def _special_condition_relevance_score(
        self,
        row: Dict[str, Any],
        special_conditions: Optional[List[str]],
    ) -> int:
        """
        사용자 특수조건(예: 군인) 적합도 점수.
        조건 키워드가 있으면 강하게 가산, 없고 명백한 타대상 전용이면 감점.
        """
        if not special_conditions:
            return 0

        blob = self._search_text_blob(row)
        score = 0
        rw = self._ranking_weights
        normalized = [str(c).strip() for c in special_conditions if str(c).strip()]
        wants_military = any(any(t in cond for t in self._MILITARY_TERMS) for cond in normalized)
        wants_youth = any("청년" in cond for cond in normalized)

        if wants_military:
            has_military_signal = any(t in blob for t in self._MILITARY_TERMS)
            if has_military_signal:
                score += rw["special_military_hit"]
            else:
                score += rw["special_military_miss"]

            penalty_hits = sum(1 for t in self._NON_MILITARY_EXCLUSIVE_HINTS if t in blob)
            if penalty_hits:
                cap = rw["special_military_penalty_cap"]
                unit = rw["special_military_penalty_unit"]
                score -= min(cap, penalty_hits * unit)
        if wants_youth:
            has_youth_signal = any(t in blob for t in self._YOUTH_TERMS)
            if has_youth_signal:
                score += rw["special_youth_hit"]
            else:
                score += rw["special_youth_miss"]
            youth_penalty_hits = sum(1 for t in self._YOUTH_EXCLUSIVE_HINTS if t in blob)
            if youth_penalty_hits:
                cap = rw["special_youth_penalty_cap"]
                unit = rw["special_youth_penalty_unit"]
                score -= min(cap, youth_penalty_hits * unit)
        return score

    def _has_military_condition(self, special_conditions: Optional[List[str]]) -> bool:
        if not special_conditions:
            return False
        normalized = [str(c).strip() for c in special_conditions if str(c).strip()]
        return any(any(t in cond for t in self._MILITARY_TERMS) for cond in normalized)

    def _condition_terms(self, condition: str) -> List[str]:
        c = (condition or "").strip()
        if not c:
            return []
        terms = [c]
        if c in self._SPECIAL_CONDITION_EXPANSION:
            terms.extend(self._SPECIAL_CONDITION_EXPANSION[c])
        return list(dict.fromkeys(t for t in terms if t))

    def _infer_special_conditions_from_request(self, request: ParsedUserRequest) -> List[str]:
        """
        Supervisor가 special_conditions를 비워서 내려준 경우를 보완한다.
        (예: '20대 청년'이 user_request_summary/raw_input에만 있을 때)
        """
        inferred: List[str] = []
        profile = request.user_profile
        merged_text = " ".join(
            x
            for x in [
                request.service_keyword or "",
                request.user_request_summary or "",
                request.raw_input or "",
            ]
            if x
        )
        if "청년" in merged_text or "20대" in merged_text:
            inferred.append("청년")
        if any(t in merged_text for t in self._MILITARY_TERMS):
            inferred.append("군인")
        if "북한이탈주민" in merged_text or "탈북민" in merged_text:
            inferred.append("북한이탈주민")
        if "등록장애인" in merged_text:
            inferred.append("등록장애인")
        if "임산부" in merged_text:
            inferred.append("임산부")

        if profile and profile.age is not None and 19 <= int(profile.age) <= 39:
            if "청년" in merged_text:
                inferred.append("청년")
        return list(dict.fromkeys(inferred))

    def _effective_special_conditions(self, request: ParsedUserRequest) -> List[str]:
        profile = request.user_profile
        base = list(profile.special_conditions) if (profile and profile.special_conditions) else []
        inferred = self._infer_special_conditions_from_request(request)
        return list(dict.fromkeys([*(str(x).strip() for x in base if str(x).strip()), *inferred]))

    def _matches_any_special_condition(
        self,
        row: Dict[str, Any],
        special_conditions: Optional[List[str]],
    ) -> bool:
        if not special_conditions:
            return False
        blob = self._search_text_blob(row)
        for cond in special_conditions:
            terms = self._condition_terms(str(cond))
            if any(t in blob for t in terms):
                return True
        return False

    def _region_relevance_score(self, row: Dict[str, Any], metro: str, district: str) -> int:
        """
        사용자 광역/기초와의 적합도. 높을수록 우선.
        타 지자체 전용 사업(서울 거주자에게는 부적합)은 음수 점수로 밀어냄.
        """
        blob = self._region_text_blob(row)
        m = (metro or "").strip()
        d = (district or "").strip()
        rw = self._ranking_weights
        score = 0
        if d and d in blob:
            score += rw["region_district_hit"]
        if m and m in blob:
            score += rw["region_metro_hit"]
        if m and "서울" in m and "서울" in blob:
            score += rw["region_seoul_pair_bonus"]
        if not blob.strip():
            score += rw["region_empty_blob_bonus"]
        if any(x in blob for x in ("전국", "국가위탁", "국토교통부", "보건복지부")):
            score += rw["region_national_marker_bonus"]
        str_r = (row.get("service_target_region") or "").strip()
        if str_r in ("", "광역시도", "전국", "시군구"):
            score += rw["region_target_region_generic_bonus"]
        # 서울 거주 시 타 시·도 전용 사업 가산 제외
        if m and "서울" in m:
            other_markers = (
                "경기도 부천",
                "부천시",
                "제주특별자치도",
                "제주시",
                "전라남도",
                "전남",
                "강원특별자치도 태백",
                "태백시",
                "경상남도",
                "경상북도",
                "전라북도",
                "충청남도",
                "충청북도",
            )
            if any(marker in blob for marker in other_markers) and "서울" not in blob:
                score += rw["region_seoul_other_locality_penalty"]
        return score

    def _subsidy_row_metropolitan_is_null(self, row: Dict[str, Any]) -> bool:
        """subsidy_light.metropolitan 이 SQL NULL인 행만 두 번째(전국·무관) 버킷 후보.

        값은 _hydrate_subsidy_light_metropolitan 에서만 채우며, light 에 행이 없으면 키를 두지 않는다.
        """
        if row.get("category") != "subsidy":
            return False
        if "metropolitan" not in row:
            return False
        return row.get("metropolitan") is None

    def _subsidy_light_nationwide_target_region_ok(self, row: Dict[str, Any]) -> bool:
        """지역 무관(전국) 버킷: subsidy_light.service_target_region 이 null/빈 값/'전국 공통' 인 경우만."""
        raw = row.get("subsidy_light_service_target_region")
        if raw is None:
            return True
        s = str(raw).strip()
        return s == "" or s == "전국 공통"

    def _subsidy_row_qualifies_nationwide_bucket(self, row: Dict[str, Any]) -> bool:
        """subsidy_light 기준 metropolitan NULL + service_target_region 은 null/전국 공통 만 전국 후보."""
        if not self._subsidy_row_metropolitan_is_null(row):
            return False
        return self._subsidy_light_nationwide_target_region_ok(row)

    def _metro_needles(self, metropolitan: str) -> List[str]:
        """사용자 광역명이 본문에 어떻게 박혀 있는지에 대응하는 부분 문자열 후보(긴 것 우선)."""
        m = (metropolitan or "").strip()
        if not m:
            return []
        needles: List[str] = [m]
        if "서울" in m:
            needles.extend(["서울특별시", "서울시", "서울"])
        elif "부산" in m:
            needles.extend(["부산광역시", "부산시", "부산"])
        elif "대구" in m:
            needles.extend(["대구광역시", "대구시", "대구"])
        elif "인천" in m:
            needles.extend(["인천광역시", "인천시", "인천"])
        elif "광주" in m and "경기" not in m:
            needles.extend(["광주광역시", "광주시", "광주"])
        elif "대전" in m:
            needles.extend(["대전광역시", "대전시", "대전"])
        elif "울산" in m:
            needles.extend(["울산광역시", "울산시", "울산"])
        elif "세종" in m:
            needles.extend(["세종특별자치시", "세종시", "세종"])
        elif "제주" in m:
            needles.extend(["제주특별자치도", "제주시", "제주"])
        elif "강원" in m:
            needles.extend(["강원특별자치도", "강원도", "강원"])
        else:
            for suf in ("특별시", "광역시", "특별자치도", "특별자치시", "도"):
                if m.endswith(suf):
                    core = m[: -len(suf)].strip()
                    if len(core) >= 2:
                        needles.append(core)
                    break
        return list(dict.fromkeys([n for n in needles if n and len(n) >= 2]))

    def _row_matches_user_metro(self, row: Dict[str, Any], metropolitan: str, district: str) -> bool:
        """행정본문에 사용자 시·도(및 가능하면 구·군) 관할이 드러나는지."""
        m = (metropolitan or "").strip()
        d = (district or "").strip()
        if not m:
            return False
        blob = self._region_text_blob(row)
        needles = sorted(self._metro_needles(m), key=len, reverse=True)
        if any(n and n in blob for n in needles):
            return True
        if d and d in blob:
            return True
        return False

    def _bucket_regional_strict(
        self,
        region_results: List[Dict[str, Any]],
        metro: str,
        district: str,
        top_k: int,
        *,
        prefetch_multiplier: int = 4,
    ) -> List[Dict[str, Any]]:
        """지역 RPC 결과 중 사용자 광역·기초와 강하게 일치하는 행만 (subsidy_light.metropolitan NULL 행은 제외)."""
        max_pick = max(top_k * prefetch_multiplier, top_k * 2, 15)
        m = (metro or "").strip()
        d = (district or "").strip()
        seen: Set[str] = set()
        out: List[Dict[str, Any]] = []

        def row_id(r: Dict[str, Any]) -> str:
            return str(r.get("key", "") or r.get("id", "") or "").strip()

        def take_tier(min_score: int) -> None:
            nonlocal out
            for r in region_results:
                rid = row_id(r)
                if not rid or rid in seen:
                    continue
                if self._subsidy_row_metropolitan_is_null(r):
                    continue
                if not self._row_matches_user_metro(r, m, d):
                    continue
                if self._region_relevance_score(r, m, d) < min_score:
                    continue
                seen.add(rid)
                out.append(r)
                if len(out) >= max_pick:
                    return

        take_tier(10)
        if len(out) < top_k:
            take_tier(5)
        return out[:max_pick]

    def _bucket_nationwide_only(
        self,
        keyword_results: List[Dict[str, Any]],
        exclude_ids: Set[str],
        top_k: int,
        *,
        prefetch_multiplier: int = 4,
    ) -> List[Dict[str, Any]]:
        """지역 필터 없는 RPC 결과에서 subsidy_light metropolitan NULL + 전국 대상 조건만, exclude_ids 제외."""
        max_pick = max(top_k * prefetch_multiplier, top_k * 2, 15)
        out: List[Dict[str, Any]] = []
        seen = set(exclude_ids)
        for r in keyword_results:
            rid = str(r.get("key", "") or r.get("id", "") or "").strip()
            if not rid or rid in seen:
                continue
            if not self._subsidy_row_qualifies_nationwide_bucket(r):
                continue
            seen.add(rid)
            out.append(r)
            if len(out) >= max_pick:
                break
        return out

    def _search_subsidy_dual_region_streams(
        self,
        query: str,
        p_metropolitan: str,
        p_district: Optional[str],
        special_conditions: Optional[List[str]],
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        거주지역 기준 후보군(subsidy_light.metropolitan 비NULL) + metropolitan NULL 후보군을 분리해 가져온다.
        이후 각각 top_k씩 잘라 최대 2*top_k개로 합친다.
        """
        keywords = query.split()
        search_query = " ".join(keywords)
        top_k = int(self.config.get("top_k", 5))
        is_military = self._has_military_condition(special_conditions)
        expanded_count = max(top_k * 10, 50) if is_military else max(top_k * 8, 40)

        shared_embedding = self._get_embedding(search_query)
        keyword_results = self.search_data(
            keywords=keywords,
            intent="SUBSIDY",
            p_metropolitan=None,
            p_district=None,
            query_embedding=shared_embedding,
            match_count_override=expanded_count,
            query_text=search_query,
        )
        region_results = self.search_data(
            keywords=keywords,
            intent="SUBSIDY",
            p_metropolitan=p_metropolitan,
            p_district=p_district,
            query_embedding=shared_embedding,
            match_count_override=expanded_count,
            query_text=search_query,
        )

        m = (p_metropolitan or "").strip()
        d = (p_district or "").strip()
        regional = self._bucket_regional_strict(
            region_results, m, d, top_k, prefetch_multiplier=4
        )
        excl = {str(r.get("key", "") or "").strip() for r in regional if r.get("key")}
        nationwide = self._bucket_nationwide_only(
            keyword_results, excl, top_k, prefetch_multiplier=4
        )
        return regional, nationwide

    def _split_hydrated_local_nationwide(
        self,
        rows: List[Dict[str, Any]],
        request: ParsedUserRequest,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """본 테이블 행을 거주 광역 일치 / 전국 버킷( light metropolitan NULL + 대상지역 조건 )으로 분리."""
        reg_out: List[Dict[str, Any]] = []
        nat_out: List[Dict[str, Any]] = []
        if not request.region:
            return [], []
        metro = (request.region.metropolitan or "").strip()
        dist = (request.region.district or "").strip() if request.region.district else ""
        seen: Set[str] = set()
        for row in rows:
            kid = str(row.get("key", "") or row.get("id", "") or "").strip()
            if not kid or kid in seen:
                continue
            if self._subsidy_row_qualifies_nationwide_bucket(row):
                seen.add(kid)
                nat_out.append(row)
            elif self._row_matches_user_metro(row, metro, dist):
                seen.add(kid)
                reg_out.append(row)
        return reg_out, nat_out

    def _subsidy_merge_dual_buckets(
        self,
        regional_rows: List[Dict[str, Any]],
        nationwide_rows: List[Dict[str, Any]],
        query: str,
        request: ParsedUserRequest,
        top_k: int,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int, int]:
        """지역 맞춤 top_k · metropolitan NULL(top_k) 행을 각각 반환한다 (순서대로 이어 붙이면 전체 후보)."""
        reg_cands = self._filter_and_rank_by_region(
            regional_rows,
            request,
            keep_n=max(top_k * 10, 50),
            apply_region=True,
        )
        nat_cands = self._filter_and_rank_by_region(
            nationwide_rows,
            request,
            keep_n=max(top_k * 10, 50),
            apply_region=False,
        )
        reg_scored = sorted(
            reg_cands,
            key=lambda r: self._query_match_score(r, query, "SUBSIDY", request),
            reverse=True,
        )
        reg_pick = reg_scored[:top_k]
        reg_keys = {
            str(r.get("key", "") or "").strip()
            for r in reg_pick
            if r.get("key") is not None and str(r.get("key", "")).strip()
        }
        nat_scored = sorted(
            nat_cands,
            key=lambda r: self._query_match_score(r, query, "SUBSIDY", request),
            reverse=True,
        )
        nat_pick: List[Dict[str, Any]] = []
        for r in nat_scored:
            k = str(r.get("key", "") or "").strip()
            if k and k in reg_keys:
                continue
            nat_pick.append(r)
            if len(nat_pick) >= top_k:
                break
        return reg_pick, nat_pick, len(reg_pick), len(nat_pick)

    def _filter_and_rank_by_region(
        self,
        rows: List[Dict[str, Any]],
        request: ParsedUserRequest,
        *,
        keep_n: Optional[int] = None,
        apply_region: bool = True,
    ) -> List[Dict[str, Any]]:
        """지역 + 특수조건 적합도 순으로 정렬하고, 명백한 불일치는 제외."""
        if not rows:
            return rows
        if (request.data_source or "").strip().upper() == "SUBSIDY":
            rows = self._filter_rows_by_subsidy_persona(rows, request)

        reg = request.region
        profile = request.user_profile
        special_conditions = self._effective_special_conditions(request)
        has_special_conditions = bool(special_conditions)
        has_region = bool(
            apply_region and reg and (reg.metropolitan or "").strip()
        )
        if not has_region and not has_special_conditions:
            return rows
        metro = (reg.metropolitan or "").strip() if reg else ""
        district = (reg.district or "").strip() if reg and reg.district else ""
        top_k = int(self.config.get("top_k", 5))
        keep = int(keep_n) if keep_n else max(top_k * 10, 50)
        scored = []
        for r in rows:
            region_score = self._region_relevance_score(r, metro, district) if has_region else 0
            cond_score = self._special_condition_relevance_score(r, special_conditions)
            scored.append((region_score + cond_score, r))
        scored.sort(key=lambda x: x[0], reverse=True)

        if has_special_conditions:
            matched_special = [
                (s, r) for s, r in scored if self._matches_any_special_condition(r, special_conditions)
            ]
            if matched_special:
                scored = matched_special
            elif self._has_military_condition(special_conditions):
                # 군인 조건인데 후보군에 군 관련 신호가 전혀 없으면
                # 무관한 지원금을 노출하지 않도록 빈 결과를 반환한다.
                return []

        # 군인 페르소나일 때는 군 관련 신호가 있는 후보를 우선 유지
        if self._has_military_condition(special_conditions):
            military_first = []
            fallback = []
            for s, r in scored:
                blob = self._search_text_blob(r)
                if any(t in blob for t in self._MILITARY_TERMS):
                    military_first.append((s, r))
                else:
                    fallback.append((s, r))
            if military_first:
                scored = military_first + fallback

        rw = self._ranking_weights
        threshold = rw["filter_threshold_default"]
        if has_special_conditions:
            threshold = rw["filter_threshold_with_special"]
        filtered = [r for s, r in scored if s >= threshold]
        if not filtered:
            filtered = [r for _, r in scored]
        return filtered[:keep]

    def search_data(
        self,
        keywords: List[str],
        intent: str = "SUBSIDY",
        p_metropolitan: Optional[str] = None,
        p_district: Optional[str] = None,
        *,
        query_embedding: Optional[List[float]] = None,
        match_count_override: Optional[int] = None,
        query_text: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """시맨틱 검색 + 지역 필터링. match_services RPC 호출.

        query_embedding이 주어지면 임베딩 API를 호출하지 않고 재사용한다.
        (지역 필터 있을 때 키워드 검색 + 지역 검색을 같은 벡터로 두 번 RPC 할 때 1회만 임베딩)
        """
        # intent가 이미 COMPLAINT/SUBSIDY로 전달됨 (map_request_to_services에서)
        source_type = "COMPLAINT" if (intent or "") == "COMPLAINT" else "SUBSIDY"
        cfg = self._config[source_type]
        search_query = " ".join(keywords)

        if query_embedding is not None:
            query_vector = query_embedding
        else:
            query_vector = self._get_embedding(search_query)
        top_k = int(self.config.get("top_k", 5))
        match_count = int(match_count_override) if match_count_override else top_k

        response = self._rpc_match_services(
            query_embedding=query_vector,
            match_threshold=float(self.config.get("match_threshold", 0.4)),
            match_count=match_count,
            p_metropolitan=p_metropolitan,
            p_district=p_district,
            p_table_name=cfg["table"],
            p_query_text=query_text,
        )

        processed = self._process_results(response, cfg)
        return self._hydrate_rows_from_main_table(processed, cfg)

    def _search_with_keyword_priority(
        self,
        query: str,
        source_type: str,
        p_metropolitan: Optional[str] = None,
        p_district: Optional[str] = None,
        special_conditions: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """지역 언급 시: 사는 지역 서비스 + 지역 무관 서비스(전국 등) + 키워드 매칭이 전부 후보군에 들어가야 함."""
        keywords = query.split()
        search_query = " ".join(keywords)
        top_k = int(self.config.get("top_k", 5))
        is_military = self._has_military_condition(special_conditions)
        # 후보군을 넓혀야 최종 재랭킹이 의미가 생김
        expanded_count = max(top_k * 10, 50) if is_military else max(top_k * 8, 40)

        if not p_metropolitan and not p_district:
            # 지역 없음: 임베딩 1회(search_data 내부)
            return self.search_data(
                keywords=keywords,
                intent=source_type,
                p_metropolitan=None,
                p_district=None,
                match_count_override=expanded_count,
                query_text=search_query,
            )

        # 지역 있음: 동일 쿼리 벡터로 RPC만 2회 (임베딩 API 1회)
        shared_embedding = self._get_embedding(search_query)

        # 1) 키워드 기준 검색 (지역 필터 없음) - 사용자 서비스 키워드 + 지역 무관(전국) 서비스 포함
        keyword_results = self.search_data(
            keywords=keywords,
            intent=source_type,
            p_metropolitan=None,
            p_district=None,
            query_embedding=shared_embedding,
            match_count_override=expanded_count,
            query_text=search_query,
        )

        # 2) 사는 지역 필터 검색 - 해당 지역 제공 서비스
        region_results = self.search_data(
            keywords=keywords,
            intent=source_type,
            p_metropolitan=p_metropolitan,
            p_district=p_district,
            query_embedding=shared_embedding,
            match_count_override=expanded_count,
            query_text=search_query,
        )

        # 3) 병합: 사는 지역 + 지역 무관(전국) 서비스만. 다른 지역 전용 서비스는 제외
        #    - region 먼저 (사는 지역), 그 다음 keyword — 광역/service_target_region/기관명 기준
        seen_ids: set = set()
        merged = []
        user_region = (p_metropolitan or "").strip()
        pd = (p_district or "").strip()

        def is_ok_for_user(row: dict) -> bool:
            if not user_region:
                return True
            return self._region_relevance_score(row, user_region, pd) >= -8

        for row in region_results:
            rid = str(row.get("key", ""))
            if rid and rid not in seen_ids:
                seen_ids.add(rid)
                merged.append(row)
        for row in keyword_results:
            kid = str(row.get("key", ""))
            if kid and kid not in seen_ids and is_ok_for_user(row):
                seen_ids.add(kid)
                merged.append(row)
        return merged[: max(top_k * 10, 50)]

    def map_request_to_services(self, request: ParsedUserRequest) -> EvidencePack:
        """ParsedUserRequest 기준으로 시맨틱 검색 수행."""
        query = self._build_search_query(request)
        if not query.strip():
            return EvidencePack(
                parsed_request=request,
                items=[],
                mapping_summary="No search query available. service_keyword or raw_input required.",
            )

        data_source = request.data_source
        intent = request.intent or "서비스조회"

        # data_source → source_type (COMPLAINT/SUBSIDY)
        if data_source == "COMPLAINT":
            source_type = "COMPLAINT"
        elif data_source == "SUBSIDY":
            source_type = "SUBSIDY"
        else:
            source_type = "SUBSIDY"  # 미지정 시 기본 SUBSIDY

        # 민원(COMPLAINT): DB에 지역이 거의 없어 RPC/재랭킹에 사용자 지역을 넣지 않음(전국 단위).
        p_metropolitan = None
        p_district = None
        if source_type != "COMPLAINT" and request.region:
            p_metropolitan = request.region.metropolitan
            p_district = request.region.district
        # 평가/일반 질의에서 '전국'·'무관'은 실질적으로 지역 필터를 끄는 게 정확도에 유리함
        if (p_metropolitan or "").strip() in ("전국", "전국 공통", "무관"):
            p_metropolitan = None
            p_district = None

        top_k = int(self.config.get("top_k", 5))
        subsidy_dual_region = (
            source_type == "SUBSIDY"
            and request.region is not None
            and (request.region.metropolitan or "").strip() not in ("", "전국", "전국 공통", "무관")
        )
        dual_merged = False
        reg_bucket_n = 0
        nat_bucket_n = 0
        reg_rows: List[Dict[str, Any]] = []
        nat_rows: List[Dict[str, Any]] = []

        try:
            # COMPLAINT: complaint_index 텍스트 검색 + complaint_detail 상세.
            # complaint_detail 은 match_services(임베딩·한글 통합 스키마)와 맞지 않아 시맨틱 RPC 보강은 하지 않음.
            if source_type == "COMPLAINT":
                raw = self._search_via_text_index(query, request, source_type)
            elif subsidy_dual_region:
                reg_cands, nat_cands = self._search_subsidy_dual_region_streams(
                    query=query,
                    p_metropolitan=(request.region.metropolitan if request.region else None) or "",
                    p_district=request.region.district if request.region else None,
                    special_conditions=self._effective_special_conditions(request),
                )
                reg_rows, nat_rows, reg_bucket_n, nat_bucket_n = self._subsidy_merge_dual_buckets(
                    reg_cands, nat_cands, query, request, top_k
                )
                dual_merged = True
                raw = reg_rows + nat_rows
            else:
                # SUBSIDY: 지역 없거나 전국·무관이면 기존 단일 스트림
                raw = self._search_with_keyword_priority(
                    query=query,
                    source_type=source_type,
                    p_metropolitan=p_metropolitan,
                    p_district=p_district,
                    special_conditions=self._effective_special_conditions(request),
                )
        except Exception as e:
            self._db_trace("map_request_to_services 시맨틱 경로 예외", error=repr(e))
            raw = []
            if subsidy_dual_region:
                try:
                    wide = self._search_via_text_index(
                        query, request, "SUBSIDY", expand_pool=True
                    )
                    reg_s, nat_s = self._split_hydrated_local_nationwide(wide, request)
                    reg_rows, nat_rows, reg_bucket_n, nat_bucket_n = self._subsidy_merge_dual_buckets(
                        reg_s, nat_s, query, request, top_k
                    )
                    raw = reg_rows + nat_rows
                    dual_merged = bool(raw)
                except Exception as e2:
                    self._db_trace("SUBSIDY 이중 텍스트 폴백 예외", error=repr(e2))
                    dual_merged = False
            if not dual_merged:
                raw = self._search_via_text_index(query, request, source_type)
                dual_merged = False

        # 2차 재랭킹: 지역/페르소나 점수 + 쿼리 매칭 점수 (민원은 지역 점수 미적용)
        if not dual_merged:
            raw = self._filter_and_rank_by_region(
                raw,
                request,
                keep_n=max(top_k * 10, 50),
                apply_region=source_type != "COMPLAINT",
            )
            reranked = []
            for r in raw:
                base = self._query_match_score(r, query, source_type, request)
                reranked.append((base, r))
            reranked.sort(key=lambda x: x[0], reverse=True)
            raw = [r for _, r in reranked][:top_k]
            mapping_summary = f"Matched {len(raw)} candidates from Supabase."
        else:
            mapping_summary = (
                f"Matched {len(raw)} candidates from Supabase "
                f"(거주지역 맞춤 {reg_bucket_n}건, 전국·무관 {nat_bucket_n}건)."
            )

        if dual_merged:
            reg_items = [self._row_to_evidence_item(row) for row in reg_rows]
            nat_items = [self._row_to_evidence_item(row) for row in nat_rows]
            items = reg_items + nat_items
            return EvidencePack(
                parsed_request=request,
                items=items,
                mapping_summary=mapping_summary,
                subsidy_regional_items=reg_items,
                subsidy_nationwide_items=nat_items,
            )

        items = [self._row_to_evidence_item(row) for row in raw]
        return EvidencePack(
            parsed_request=request,
            items=items,
            mapping_summary=mapping_summary,
        )

    def map_case_to_services(self, case: Case) -> EvidencePack:
        """Case 입력 호환."""
        request = self._case_to_request(case)
        return self.map_request_to_services(request)

    def _get_supabase_client(
        self,
        supabase_url: Optional[str] = None,
        supabase_key: Optional[str] = None,
    ) -> SyncPostgrestClient:
        url = (supabase_url or os.getenv("SUPABASE_URL") or "").strip()
        key = (
            supabase_key
            or os.getenv("SUPABASE_SERVICE_KEY")
            or os.getenv("SUPABASE_ANON_KEY")
            or ""
        ).strip()
        if not url or not key:
            raise RuntimeError("Missing SUPABASE_URL / SUPABASE_SERVICE_KEY or SUPABASE_ANON_KEY.")
        base = url.rstrip("/") + "/rest/v1" if "/rest/v1" not in url else url.rstrip("/")
        return SyncPostgrestClient(
            base,
            headers={"apikey": key, "Authorization": f"Bearer {key}"},
        )

    def _get_embedding(self, text: str) -> List[float]:
        """OpenAI text-embedding-3-small (1536 dim)"""
        resp = self.openai_client.embeddings.create(
            input=text,
            model="text-embedding-3-small",
        )
        return resp.data[0].embedding

    def _rpc_match_services(
        self,
        query_embedding: List[float],
        match_threshold: float,
        match_count: int,
        p_metropolitan: Optional[str] = None,
        p_district: Optional[str] = None,
        p_table_name: str = "subsidy_detail",
        p_query_text: Optional[str] = None,
    ) -> List[Dict]:
        """match_services RPC 호출 (PostgREST)"""
        import httpx

        url = os.getenv("SUPABASE_URL", "").rstrip("/")
        key = (
            os.getenv("SUPABASE_SERVICE_KEY")
            or os.getenv("SUPABASE_ANON_KEY")
            or ""
        ).strip()
        rpc_url = f"{url}/rest/v1/rpc/match_services"

        payload = {
            "query_embedding": query_embedding,
            "match_threshold": match_threshold,
            "match_count": match_count,
            "p_metropolitan": p_metropolitan,
            "p_district": p_district,
            "p_table_name": p_table_name,
            "p_query_text": p_query_text,
        }

        with httpx.Client(timeout=30) as client:
            headers = {"apikey": key, "Authorization": f"Bearer {key}", "Content-Type": "application/json"}
            r = client.post(rpc_url, json=payload, headers=headers)
            if r.status_code >= 400 and p_query_text is not None:
                # 구버전 RPC(6인자) 호환: p_query_text 제거 후 1회 재시도
                payload_legacy = dict(payload)
                payload_legacy.pop("p_query_text", None)
                r = client.post(rpc_url, json=payload_legacy, headers=headers)
            r.raise_for_status()
            return r.json() or []

    def _process_results(self, data: List[Dict], cfg: Dict) -> List[Dict]:
        """match_services RPC 결과 → row dict (컬럼 전부 유지, ServiceRecord·하이드레이션용)."""
        pk = cfg.get("pk", "id")
        processed = []
        for row in data:
            rid = row.get("id") if row.get("id") is not None else row.get("key")
            item: Dict[str, Any] = {
                "key": str(rid) if rid is not None else "",
                "category": cfg["category"],
            }
            for k, v in row.items():
                if k == "id" or k == pk:
                    continue
                item[k] = v
            item["similarity"] = row.get("similarity")
            for db_col, schema_field in cfg["fields"].items():
                if db_col in row and row[db_col] is not None:
                    item[schema_field] = row[db_col]
            processed.append(item)
        return processed

    def _hydrate_rows_from_main_table(self, rows: List[Dict], cfg: Dict) -> List[Dict]:
        """RPC/인덱스에 없는 컬럼을 본 테이블 select(*)으로 보강 (CSV 전 컬럼 활용)."""
        if not rows:
            return rows
        table = cfg["table"]
        raw_ids: List[Any] = []
        for r in rows:
            rid = r.get("key") or r.get("id")
            if rid is not None and str(rid).strip() != "":
                raw_ids.append(rid)
        if not raw_ids:
            return rows
        pk = cfg.get("pk", "id")
        try:
            resp = self.supabase.table(table).select("*").in_(pk, raw_ids).execute()
            full_rows = resp.data or []
            by_id: Dict[str, Dict[str, Any]] = {}
            for fr in full_rows:
                iid = fr.get(pk)
                if iid is None:
                    continue
                by_id[str(iid)] = fr
            out: List[Dict[str, Any]] = []
            for r in rows:
                rid = r.get("key") or r.get("id")
                if rid is None:
                    out.append(r)
                    continue
                full = by_id.get(str(rid))
                if not full:
                    out.append(r)
                    continue
                merged = dict(full)
                merged.update(r)
                merged["key"] = str(rid)
                merged["category"] = r.get("category", cfg["category"])
                if not merged.get("광역") and merged.get("service_target_region"):
                    merged["광역"] = merged.get("service_target_region")
                out.append(merged)
            if cfg.get("category") == "subsidy":
                return self._hydrate_subsidy_light_metropolitan(out, pk)
            return out
        except Exception as e:
            self._db_trace("_hydrate_rows_from_main_table 예외", table=table, error=repr(e))
            return rows

    def _hydrate_subsidy_light_metropolitan(
        self, rows: List[Dict[str, Any]], pk: str = "key"
    ) -> List[Dict[str, Any]]:
        """subsidy_light.metropolitan 만 보강 (두 번째 버킷 분리 기준). light 에 없으면 metropolitan 키 제거."""
        if not rows:
            return rows
        raw_ids: List[Any] = []
        for r in rows:
            rid = r.get("key") or r.get(pk) or r.get("id")
            if rid is not None and str(rid).strip() != "":
                raw_ids.append(rid)
        if not raw_ids:
            return rows
        try:
            resp = (
                self.supabase.table("subsidy_light")
                .select(f"{pk}, metropolitan, service_target_region")
                .in_(pk, raw_ids)
                .execute()
            )
            by_light: Dict[str, Dict[str, Any]] = {}
            for fr in resp.data or []:
                iid = fr.get(pk)
                if iid is None:
                    continue
                by_light[str(iid)] = {
                    "metropolitan": fr.get("metropolitan"),
                    "service_target_region": fr.get("service_target_region"),
                }
            out2: List[Dict[str, Any]] = []
            for r in rows:
                nr = dict(r)
                rid = nr.get("key") or nr.get(pk) or nr.get("id")
                if rid is None:
                    out2.append(nr)
                    continue
                sid = str(rid)
                if sid in by_light:
                    lit = by_light[sid]
                    nr["metropolitan"] = lit.get("metropolitan")
                    # 전국 버킷 필터용(subsidy_light 원본). 본문 service_target_region 과 혼동 방지
                    nr["subsidy_light_service_target_region"] = lit.get("service_target_region")
                else:
                    nr.pop("metropolitan", None)
                    nr.pop("subsidy_light_service_target_region", None)
                out2.append(nr)
            return out2
        except Exception as e:
            self._db_trace("_hydrate_subsidy_light_metropolitan 예외", error=repr(e))
            out2 = []
            for r in rows:
                nr = dict(r)
                nr.pop("metropolitan", None)
                nr.pop("subsidy_light_service_target_region", None)
                out2.append(nr)
            return out2

    def _row_to_evidence_item(self, row: Dict) -> EvidenceItem:
        """검색 결과 row → EvidenceItem"""
        ds = None
        if row.get("category") == "complaint":
            ds = "COMPLAINT"
        elif row.get("category") == "subsidy":
            ds = "SUBSIDY"
        service = service_record_from_row(row, data_source=ds)
        if row.get("match_reason"):
            why = str(row["match_reason"]).strip() or None
        else:
            sim = row.get("similarity")
            why = f"유사도 {sim:.2f}" if sim is not None else None
        return EvidenceItem(service=service, why_matched=why)

    # 특정 키워드 시 연관 검색어 추가 (일반 서비스 누락 방지)
    _QUERY_EXPANSION: Dict[str, List[str]] = {
        "출산지원금": ["출산", "출산축하금", "출산양육비"],
        "출산": ["출산지원금", "출산축하금", "출산양육비"],
        "군인": ["장병", "군복무", "현역", "제대군인"],
        "청년": ["청년정책", "청년지원", "미취업청년", "청년도약", "청년수당"],
    }

    def _build_search_query(self, request: ParsedUserRequest) -> str:
        parts = []
        effective_special_conditions = self._effective_special_conditions(request)
        if request.service_keyword:
            kw = request.service_keyword.strip()
            if kw in ("지원", "지원금", "복지", "혜택"):
                # 너무 넓은 키워드는 페르소나와 결합해 검색 의도를 구체화
                if "청년" in effective_special_conditions:
                    parts.append("청년 지원금")
                    parts.append("청년정책")
                elif "군인" in effective_special_conditions:
                    parts.append("군인 지원금")
                else:
                    parts.append(kw)
            else:
                parts.append(kw)
            # 연관 검색어 추가 (예: 출산지원금 → 출산축하금·출산양육비 등 일반 출산 혜택 포함)
            for base, expansions in self._QUERY_EXPANSION.items():
                if base in kw and base != kw:
                    parts.extend(expansions)
                    break
                elif kw == base:
                    parts.extend(expansions)
                    break
        if request.service_category:
            parts.append(request.service_category.strip())
        if request.user_request_summary:
            parts.append(request.user_request_summary.strip())
        if effective_special_conditions:
            for cond in effective_special_conditions:
                c = (cond or "").strip()
                if not c:
                    continue
                parts.append(c)
                if c in self._SPECIAL_CONDITION_EXPANSION:
                    parts.extend(self._SPECIAL_CONDITION_EXPANSION[c])
                for base, expansions in self._QUERY_EXPANSION.items():
                    if base in c or c == base:
                        parts.extend(expansions)
                        break
        if request.raw_input and not parts:
            parts.append(request.raw_input.strip())
        return " ".join(dict.fromkeys(parts))  # 중복 제거

    def _case_to_request(self, case: Case) -> ParsedUserRequest:
        """Case → ParsedUserRequest 변환."""
        region = None
        if case.user_profile and case.user_profile.region:
            region = Region(metropolitan=case.user_profile.region, district=None)

        profile = None
        if case.user_profile:
            profile = ParsedUserProfile(
                age=case.user_profile.age,
                income_bracket=case.user_profile.income_bracket,
                family_status=case.user_profile.family_status,
                special_conditions=[],
            )

        valid_intents = {"서비스조회", "신청방법안내", "구비서류안내", "자격요건확인", "비용안내", "기타"}
        intent = case.case_type if case.case_type in valid_intents else None

        data_source = None
        ct = (case.case_type or "").strip()
        if "민원" in ct or "COMPLAINT" in ct.upper():
            data_source = "COMPLAINT"
        elif "지원" in ct or "SUBSIDY" in ct.upper():
            data_source = "SUBSIDY"

        service_keyword = case.event_type or ""
        metro = region.metropolitan if region else None
        follow_up_needed = False
        if data_source == "COMPLAINT":
            if not (intent and str(intent).strip() and service_keyword and str(service_keyword).strip()):
                follow_up_needed = True
        elif data_source == "SUBSIDY":
            if not (
                intent
                and str(intent).strip()
                and service_keyword
                and str(service_keyword).strip()
                and metro
                and str(metro).strip()
            ):
                follow_up_needed = True

        return ParsedUserRequest(
            data_source=data_source,
            intent=intent,
            service_keyword=service_keyword,
            service_category=None,
            region=region,
            user_profile=profile,
            applicant_type=None,
            preferred_method=None,
            missing_fields=[],
            follow_up_needed=follow_up_needed,
            follow_up_questions=[],
            user_request_summary=case.raw_history,
            raw_input=" ".join(
                filter(None, [case.event_type, case.case_type, case.constraints, case.raw_history])
            ),
        )

    def fetch_service_detail(
        self,
        service_id: str,
        data_source: str = "SUBSIDY",
    ) -> Optional[EvidenceItem]:
        """단일 서비스 상세 조회. selected_service_id로 선택된 서비스의 구비서류·신청수단 등 전체 정보 반환."""
        if not service_id or not service_id.strip():
            return None
        sid = service_id.strip()
        cfg = self._config["COMPLAINT" if data_source == "COMPLAINT" else "SUBSIDY"]
        table = cfg["table"]
        pk = cfg.get("pk", "id")
        try:
            # COMPLAINT_… / SUBSIDY_… 문자열 키 또는 숫자 id
            resp = (
                self.supabase.table(table)
                .select("*")
                .eq(pk, sid)
                .limit(1)
                .execute()
            )
            rows = resp.data or []
            if not rows and pk == "key" and cfg.get("category") == "complaint":
                for alt in self._complaint_row_key_lookup_variants(sid):
                    if alt == sid:
                        continue
                    resp = (
                        self.supabase.table(table)
                        .select("*")
                        .eq(pk, alt)
                        .limit(1)
                        .execute()
                    )
                    rows = resp.data or []
                    if rows:
                        break
            if not rows and pk == "key" and cfg.get("category") != "complaint":
                st = "SUBSIDY"
                nk = self._normalize_service_key(sid, st)
                if nk != sid:
                    resp = (
                        self.supabase.table(table)
                        .select("*")
                        .eq(pk, nk)
                        .limit(1)
                        .execute()
                    )
                    rows = resp.data or []
            if not rows and pk == "id":
                num_match = re.search(r"\d+", sid)
                if num_match:
                    lookup_id = int(num_match.group())
                    resp = (
                        self.supabase.table(table)
                        .select("*")
                        .eq("id", lookup_id)
                        .limit(1)
                        .execute()
                    )
                    rows = resp.data or []
                    if not rows:
                        for alt in (
                            f"SUBSIDY_{lookup_id}",
                            f"COMPLAINT_{lookup_id}",
                            str(lookup_id),
                        ):
                            resp = (
                                self.supabase.table(table)
                                .select("*")
                                .eq(pk, alt)
                                .limit(1)
                                .execute()
                            )
                            rows = resp.data or []
                            if rows:
                                break
            if not rows:
                return None
            r = rows[0]
            row_dict: Dict[str, Any] = {k: v for k, v in r.items() if k != pk}
            row_dict["key"] = str(r.get(pk, ""))
            row_dict["category"] = cfg["category"]
            row_dict["match_reason"] = "사용자가 선택한 서비스 상세 조회"
            return self._row_to_evidence_item(row_dict)
        except Exception:
            return None

    def _fetch_full_service_details(
        self,
        keys: List[tuple],
        main_table: str,
        cfg: Dict,
        *,
        complaint_index_search_text: Optional[Dict[str, str]] = None,
    ) -> List[Dict]:
        """key 목록으로 본 테이블(subsidy_detail / complaint_detail 등)에서 상세 조회."""
        if not keys:
            return []
        id_list = [k[0] for k in keys]  # index key (앱에선 service_id로 사용되는 값)
        title_by_id = {k[0]: k[1] for k in keys}
        pk = cfg.get("pk", "id")
        source_type = "COMPLAINT" if cfg.get("category") == "complaint" else "SUBSIDY"

        # 키 표준화 (특히 COMPLAINT_ prefix 제거)
        id_list_norm = [self._normalize_service_key(k, source_type) for k in id_list]
        title_by_id = {self._normalize_service_key(k, source_type): v for k, v in title_by_id.items()}

        def norm_k(k: Any) -> str:
            return self._normalize_service_key(str(k), source_type)

        self._db_trace(
            "fetch_full_service_details 시작",
            table=main_table,
            pk=pk,
            source_type=source_type,
            key_count=len(id_list_norm),
            keys_sample=id_list_norm[:8],
        )

        def build_row_m(r: Dict[str, Any], input_key: str) -> Dict[str, Any]:
            row_m: Dict[str, Any] = {kk: vv for kk, vv in r.items() if kk != pk}
            row_m["key"] = norm_k(input_key)
            row_m["category"] = cfg["category"]
            row_m["서비스명"] = (
                r.get("서비스명")
                or r.get("service_summary")
                or title_by_id.get(row_m["key"], "")
            )
            row_m["광역"] = r.get("광역") or r.get("service_target_region")
            row_m["match_reason"] = "텍스트 검색으로 매칭"
            return row_m

        row_by_norm: Dict[str, Dict[str, Any]] = {}

        def ingest_rows(
            rows: List[Dict[str, Any]],
            strategy: str,
            *,
            link_column: Optional[str] = None,
        ) -> None:
            for r in rows:
                ik: Optional[str] = None
                if link_column:
                    lv = r.get(link_column)
                    if lv is not None:
                        lvs = str(lv).strip()
                        for cand in id_list_norm:
                            cs = str(cand).strip()
                            if cs == lvs or norm_k(cand) == norm_k(lvs):
                                ik = cand
                                break
                if not ik:
                    ik = self._map_db_pk_to_input_key(r.get(pk), id_list_norm, source_type)
                if not ik:
                    self._db_trace(
                        "fetch_full 행을 입력 key에 매핑 실패",
                        strategy=strategy,
                        pk_value=r.get(pk),
                        link_column=link_column,
                        link_value=(r.get(link_column) if link_column else None),
                    )
                    continue
                nk = norm_k(ik)
                if nk not in row_by_norm:
                    row_m = build_row_m(r, ik)
                    if complaint_index_search_text:
                        st = complaint_index_search_text.get(nk)
                        if st:
                            existing = str(row_m.get("search_text") or "")
                            if len(st) >= len(existing):
                                row_m["search_text"] = st
                    row_by_norm[nk] = row_m

        # 1) 문자열 pk 일괄 조회 — "1550000-0094" 를 int(1550000) 으로 잘라 쓰지 않음
        str_cands = list(dict.fromkeys(str(k).strip() for k in id_list_norm if str(k).strip()))
        if source_type == "COMPLAINT":
            expanded: List[str] = []
            for s in str_cands:
                expanded.extend(self._complaint_row_key_lookup_variants(s))
            str_cands = list(dict.fromkeys(expanded))
        if str_cands:
            try:
                self._db_trace(
                    "fetch_full in_ 문자열",
                    table=main_table,
                    n=len(str_cands),
                    sample=str_cands[:5],
                )
                resp = self.supabase.table(main_table).select("*").in_(pk, str_cands).execute()
                rows = resp.data or []
                self._db_trace("fetch_full in_ 문자열 응답", row_count=len(rows))
                ingest_rows(rows, "in_string")
            except Exception as e:
                self._db_trace("fetch_full in_ 문자열 예외", error=repr(e))

        # 2) 숫자만인 id (아직 없는 행만) — 레거시 테이블 PK 가 정수인 경우
        if pk == "id":
            missing_digit_keys = [
                str(k).strip()
                for k in id_list_norm
                if norm_k(k) not in row_by_norm and str(k).strip().isdigit()
            ]
            int_cands = list(dict.fromkeys(int(x) for x in missing_digit_keys))
            if int_cands:
                try:
                    self._db_trace("fetch_full in_ 정수", n=len(int_cands), sample=int_cands[:5])
                    resp = self.supabase.table(main_table).select("*").in_(pk, int_cands).execute()
                    rows = resp.data or []
                    self._db_trace("fetch_full in_ 정수 응답", row_count=len(rows))
                    ingest_rows(rows, "in_int")
                except Exception as e:
                    self._db_trace("fetch_full in_ 정수 예외", error=repr(e))

        # 3) 단건 폴백
        still = [k for k in id_list_norm if norm_k(k) not in row_by_norm]
        for k in still[:40]:
            ks = str(k).strip()
            if source_type == "COMPLAINT":
                variants: List[Any] = list(self._complaint_row_key_lookup_variants(ks))
            else:
                variants = [ks]
                if ks.isdigit():
                    variants.append(int(ks))
            for var in variants:
                try:
                    self._db_trace("fetch_full eq 단건", key=k, variant=repr(var))
                    resp = (
                        self.supabase.table(main_table).select("*").eq(pk, var).limit(1).execute()
                    )
                    rows = resp.data or []
                    if rows:
                        ingest_rows(rows, "eq_single")
                    if norm_k(k) in row_by_norm:
                        break
                except Exception as e:
                    self._db_trace(
                        "fetch_full eq 단건 예외",
                        key=k,
                        variant=repr(var),
                        error=repr(e),
                    )

        # 4) 민원: 인덱스 key(업무코드) ≠ 본테이블 PK id 인 스키마 — 보조 컬럼으로 일괄 조회
        if source_type == "COMPLAINT":
            extra = self.config.get("complaint_lookup_columns")
            if extra is None:
                extra = os.getenv("IRMA_COMPLAINT_LOOKUP_COLUMNS", "")
            alt_cols = [c.strip() for c in str(extra).split(",") if c.strip()]
            for col in alt_cols:
                if col == pk:
                    continue
                still_keys = [k for k in id_list_norm if norm_k(k) not in row_by_norm]
                if not still_keys:
                    break
                missing_cands = list(dict.fromkeys(str(k).strip() for k in still_keys))
                try:
                    self._db_trace(
                        "fetch_full 보조컬럼 in_",
                        column=col,
                        n=len(missing_cands),
                        sample=missing_cands[:5],
                    )
                    resp = self.supabase.table(main_table).select("*").in_(col, missing_cands).execute()
                    rows = resp.data or []
                    self._db_trace(
                        "fetch_full 보조컬럼 응답",
                        column=col,
                        row_count=len(rows),
                    )
                    ingest_rows(rows, f"in_alt:{col}", link_column=col)
                except Exception as e:
                    self._db_trace(
                        "fetch_full 보조컬럼 예외",
                        column=col,
                        error=repr(e),
                    )

        out: List[Dict[str, Any]] = []
        for k0, title in keys:
            nk = norm_k(k0)
            if nk in row_by_norm:
                out.append(row_by_norm[nk])
            else:
                self._db_trace("fetch_full 최종 누락", normalized_key=nk, title=str(title)[:80])
                out.append({
                    "key": nk,
                    "category": cfg["category"],
                    "서비스명": title_by_id.get(nk, title),
                    "required_documents": None,
                    "application_channel": None,
                    "match_reason": "텍스트 검색 일치 (본 테이블에 해당 행 없음)",
                    "광역": None,
                })

        self._db_trace(
            "fetch_full_service_details 종료",
            hydrated=len(row_by_norm),
            requested=len(keys),
        )
        return out

    def _search_via_text_index(
        self,
        query: str,
        request: ParsedUserRequest,
        source_type: str,
        *,
        expand_pool: bool = False,
    ) -> List[Dict]:
        """시맨틱 실패 시 텍스트 검색 폴백 (subsidy_index/complaint_index)"""
        top_k = int(self.config.get("top_k", 5))
        if expand_pool and source_type == "SUBSIDY":
            score_break = max(top_k * 40, 120)
            rank_slice = max(top_k * 25, 80)
            per_tok_limit = max(top_k * 8, 40)
        else:
            score_break = max(top_k * 3, 15)
            rank_slice = max(top_k * 3, 15)
            per_tok_limit = top_k * 2
        if source_type == "COMPLAINT":
            toks = self._complaint_index_search_tokens(query, request)
        else:
            toks = self._tokenize(query)[:10]
        if not toks:
            return []

        table = "subsidy_index" if source_type == "SUBSIDY" else "complaint_index"
        cfg = self._config[source_type]
        scored: Dict[str, int] = {}
        complaint_kw_hits: Dict[str, Set[str]] = {}  # complaint key -> matched words
        complaint_phrase_hit: Set[str] = set()  # key with exact phrase hit
        title_by_key: Dict[str, str] = {}
        complaint_index_search_text: Optional[Dict[str, str]] = (
            {} if source_type == "COMPLAINT" else None
        )
        complaint_kw_words: List[str] = (
            self._complaint_keyword_words(request) if source_type == "COMPLAINT" else []
        )
        complaint_kw_phrase = (request.service_keyword or "").strip() if source_type == "COMPLAINT" else ""
        complaint_kw_phrase_compact = (
            re.sub(r"\s+", "", complaint_kw_phrase) if complaint_kw_phrase else ""
        )

        for tok in toks:
            try:
                if source_type == "SUBSIDY":
                    for col in ("service_name", "search_text"):
                        resp = (
                            self.supabase.table(table)
                            .select("key,service_name")
                            .ilike(col, f"%{tok}%")
                            .limit(per_tok_limit)
                            .execute()
                        )
                        for r in (resp.data or []):
                            k = r.get("key")
                            if k:
                                kk = str(k)
                                title_by_key[kk] = str(r.get("service_name") or kk)
                                scored[kk] = scored.get(kk, 0) + (8 if col == "service_name" else 4)
                        if len(scored) >= score_break:
                            break
                else:
                    resp = (
                        self.supabase.table(table)
                        # complaint_index는 service_name 컬럼이 없을 수 있어 key/search_text만 사용
                        .select("key,search_text")
                        .ilike("search_text", f"%{tok}%")
                        .limit(max(top_k * 6, 30))
                        .execute()
                    )
                    for r in (resp.data or []):
                        k = r.get("key")
                        if k:
                            kk = str(k)
                            st = str(r.get("search_text") or "")
                            parsed = self._complaint_service_title_from_search_text(st)
                            title_by_key[kk] = parsed if parsed else title_by_key.get(kk, kk)
                            if complaint_index_search_text is not None and st.strip():
                                nk = self._normalize_service_key(kk, "COMPLAINT")
                                prev = complaint_index_search_text.get(nk, "")
                                if len(st) > len(prev):
                                    complaint_index_search_text[nk] = st
                            # 기본: 토큰 ILIKE 히트는 소폭 가산
                            scored[kk] = scored.get(kk, 0) + 5

                            # 추가: service_keyword 단어가 많이 겹칠수록(유니크) 기하급수 보너스
                            if complaint_kw_words:
                                hit = complaint_kw_hits.setdefault(kk, set())
                                for w in complaint_kw_words:
                                    if w and w in st:
                                        hit.add(w)

                            # 원문(구문) 매치: 강한 신호(+80)를 1회만 부여
                            if complaint_kw_phrase and kk not in complaint_phrase_hit:
                                if complaint_kw_phrase in st:
                                    complaint_phrase_hit.add(kk)
                                elif complaint_kw_phrase_compact:
                                    st_compact = re.sub(r"\s+", "", st)
                                    if complaint_kw_phrase_compact in st_compact:
                                        complaint_phrase_hit.add(kk)
            except Exception as e:
                self._db_trace("_search_via_text_index 토큰 검색 예외", token=tok, error=repr(e))

        if source_type == "COMPLAINT" and complaint_kw_hits:
            for kk, ws in complaint_kw_hits.items():
                bonus = self._complaint_overlap_exp_bonus(len(ws))
                if bonus:
                    scored[kk] = scored.get(kk, 0) + bonus
        if source_type == "COMPLAINT" and complaint_phrase_hit:
            for kk in complaint_phrase_hit:
                scored[kk] = scored.get(kk, 0) + 80

        if source_type == "COMPLAINT":
            # 원문(구문) 매치가 있으면 해당 후보를 우선 선발.
            # 비원문 후보는 최소 점수 컷을 적용해 엉뚱한 서비스 노출을 줄인다.
            phrase_min_slots = max(1, int(round(top_k * 0.6)))
            non_phrase_min_score = 60

            phrase_ranked = sorted(
                [(k, s) for k, s in scored.items() if k in complaint_phrase_hit],
                key=lambda kv: kv[1],
                reverse=True,
            )
            non_phrase_ranked = sorted(
                [
                    (k, s)
                    for k, s in scored.items()
                    if k not in complaint_phrase_hit and s >= non_phrase_min_score
                ],
                key=lambda kv: kv[1],
                reverse=True,
            )

            ranked: List[Tuple[str, int]] = []
            ranked.extend(phrase_ranked[:phrase_min_slots])
            for k, s in phrase_ranked[phrase_min_slots:]:
                ranked.append((k, s))
                if len(ranked) >= rank_slice:
                    break
            if len(ranked) < rank_slice:
                for k, s in non_phrase_ranked:
                    ranked.append((k, s))
                    if len(ranked) >= rank_slice:
                        break

            # 컷 적용 후 후보가 너무 적으면 최소한의 복구(스코어 전체 순)로 빈 결과 방지
            if not ranked:
                ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
        else:
            ranked = sorted(scored.items(), key=lambda kv: kv[1], reverse=True)
        keys: List[tuple] = []
        for k, _s in ranked[:rank_slice]:
            kk = self._normalize_service_key(k, "COMPLAINT" if source_type == "COMPLAINT" else "SUBSIDY")
            keys.append((kk, title_by_key.get(k, kk)))

        # subsidy_index/complaint_index에는 구비서류·신청수단이 없음 → 본 테이블에서 상세 조회
        main_table = cfg["table"]
        self._db_trace(
            "_search_via_text_index → 본 테이블 상세",
            source_type=source_type,
            index_table=table,
            main_table=main_table,
            candidate_keys=len(keys),
            keys_sample=[k[0] for k in keys[:6]],
        )
        out = self._fetch_full_service_details(
            keys,
            main_table,
            cfg,
            complaint_index_search_text=complaint_index_search_text,
        )
        if source_type == "SUBSIDY":
            out = self._hydrate_subsidy_light_metropolitan(out, cfg.get("pk", "key"))
        return out
