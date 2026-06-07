from __future__ import annotations

import re
from typing import List, Optional

from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

from config.prompts import SUPERVISOR_SYSTEM_PROMPT
from tools.schemas import (
    EvidencePack,
    ParsedUserProfile,
    ParsedUserRequest,
    SubsidyPersonaGates,
    infer_data_source_from_service_id,
)

# 주제 전환 감지(이전 data_source 고착 방지). 유사 표현은 프롬프트 [주제 전환]과 함께 유지.
_TOPIC_SWITCH_RE = re.compile(
    r"(다른\s*거|다른\s*것|딴\s*거|딴\s*것|이제\s*다른|새로\s*찾|주제\s*바꿔|"
    r"지원\s*말고|지원금\s*말고|혜택\s*말고|보조금\s*말고|"
    r"이제\s*민원|민원으로|서류\s*쪽|신고\s*쪽으로|"
    r"뭐\s*다른|다른\s*거\s*찾|다른\s*것\s*찾)",
    re.IGNORECASE,
)
_COMPLAINT_LEAD_RE = re.compile(
    r"(사업자\s*등록|사업자등록|사업\s*신고|사업신고|일용직\s*신고|일용직신고|"
    r"폐업|휴업|법인\s*등록|법인등록|출생\s*신고|출생신고|전입\s*신고|전입신고|"
    r"등본|증명서|인감증명|가족관계증명|인허가|혼인\s*신고|혼인신고|출국|외국인등록)",
    re.IGNORECASE,
)
_SUBSIDY_LEAD_RE = re.compile(
    r"(지원금|보조금|바우처|양육수당|돌봄\s*지원|생활비\s*지원|"
    r"복지\s*혜택|청년\s*지원|장애인\s*지원금|출산\s*지원|한부모\s*지원)",
    re.IGNORECASE,
)
# 출산·출생 사실 + 다음 할 일 모호 질문 → 민원 vs 지원 동시 확인
_BIRTH_CONTEXT_RE = re.compile(
    r"(출산했|출생했|출산했어|출생했어|출산|출생|아기\s*낳|애\s*낳|분만|해산|신생아)",
    re.IGNORECASE,
)
_VAGUE_NEXT_STEPS_RE = re.compile(
    r"(뭐\s*해|뭐해야|뭘\s*해|뭘해야|어떻게\s*해|어떻게\s*해야|해야\s*해|할\s*일|뭐라\s*해|어떤\s*거|뭐\s*할)",
    re.IGNORECASE,
)
_EXPLICIT_BIRTH_COMPLAINT_RE = re.compile(
    r"(출생\s*신고|출생신고|신고\s*할|등록\s*할)",
    re.IGNORECASE,
)
_EXPLICIT_BIRTH_SUBSIDY_RE = re.compile(
    r"(지원금|혜택|출산\s*지원|양육|수당|바우처)",
    re.IGNORECASE,
)
# 직전 턴이 민원 vs 지원 재질문(missing_fields에 data_source)일 때 사용자 짧은 답
# (봇이 "민원 안내"를 제시한 뒤 사용자가 그 문구를 그대로 답하는 경우 등)
_DS_CLAR_COMPLAINT_RE = re.compile(
    r"(^민원\s*$|^민원이요|^민원이에요|민원\s*안내|민원\s*처리|민원\s*도움|민원\s*쪽|"
    r"서류|서류\s*처리|행정\s*처리|발급|신고|등본|증명|인감|가족관계|"
    r"전입|출생|사업자|폐업|휴업|행정|인허가|등록)",
    re.IGNORECASE,
)
_DS_CLAR_SUBSIDY_RE = re.compile(
    r"(지원금|보조금|바우처|복지|수당|양육|혜택|헤택|혜택\s*쪽|복지\s*쪽|지원금\s*쪽|돌봄|"
    r"^지원\s*$|^지원이요|^지원이에요)",
    re.IGNORECASE,
)


def _normalize_routing_typos(text: str) -> str:
    """라우팅 정규식·키워드 추론 전에만 적용하는 흔한 입력 오타 보정."""
    if not text:
        return text
    # ㅐ/ㅔ 혼동 등(민원/지원 재질문에 '혜택' 의도인데 매칭 누락되는 경우)
    return text.replace("헤택", "혜택")
# 민원↔지원 축 전환: "지원 찾아볼래"처럼 짧은 '지원'도 지원(SUBSIDY) 축으로 본다.
_NEGATED_SUBSIDY_AXIS_RE = re.compile(
    r"(지원\s*말고|지원금\s*말고|혜택\s*말고|보조금\s*말고)",
    re.IGNORECASE,
)
_EXPLICIT_SUBSIDY_AXIS_RE = re.compile(
    r"(지원금|보조금|바우처|복지\s*혜택|복지|혜택|수당|양육|"
    r"돌봄\s*지원|생활비\s*지원|청년\s*지원|장애인\s*지원금|출산\s*지원|한부모\s*지원|"
    r"지원.{0,24}(?:찾|알아|볼|받|해|할|해볼)|"
    r"^지원\s*$|지원\s*(?:이요|이에요))",
    re.IGNORECASE,
)
_EXPLICIT_COMPLAINT_AXIS_RE = re.compile(
    r"(^민원\s*$|민원\s*(?:이요|이에요|으로|쪽)|민원.{0,16}(?:찾|할|해|볼)|"
    r"서류\s*(?:쪽|발급|떼|필요)|행정\s*(?:처리|서류)|"
    r"이제\s*민원|민원으로)",
    re.IGNORECASE,
)
# 직전에 장애인 전용 등 특정 서비스를 골랐다가 비장애임을 밝힌 경우 → 상세 고정 해제 후 재검색
_DISABILITY_NEGATION_RE = re.compile(
    r"((?:나는|저는|난|전)\s*장애인이?\s*아니|"
    r"장애인이?\s*아니(?:야|요|다|었|에)|"
    r"비\s*장애|"
    r"장애(?:인)?\s*없(?:어|습니다|어요)?|"
    r"등록\s*장애인\s*아님)",
    re.IGNORECASE,
)
# "다른 거 할래" 등 → 이전에 무엇을 하던 민원/지원(data_source)부터 다시 확인
_OTHER_TOPIC_COLLOQUIAL_RE = re.compile(
    r"(다른\s*거|다른\s*것|딴\s*거|딴\s*것)\s*(할래|할게|할\s*걸|하고\s*싶|하려\s*고|해\s*볼|할\s*라고|하자)|"
    r"(뭐\s*다른|다른\s*일|새로\s*찾|뭐\s*다시|다른\s*거\s*하자|딴\s*거\s*하자)",
    re.IGNORECASE,
)

# 텍스트 패턴 → (민원·행정 검색 앵커, 지원·복지 검색 앵커).
# 생애 막걸림뿐 아니라 육아·주거·취업 등 일상 주제도 동일하게 증강한다.
# 순서 주의: 앞에서 먼저 매칭되면 뒤는 평가하지 않음 — 구체적·생애 → 일반·넓은 패턴 순.
_LIFE_DOMAIN_TRIPLES: list[tuple[re.Pattern, str, str]] = [
    (
        re.compile('결혼|혼인|신혼|웨딩|배우자', re.IGNORECASE),
        '혼인신고 가족관계증명 혼인',
        '신혼부부 결혼 지원금',
    ),
    (
        re.compile('출산|출생|신생아|분만|해산|아기\\s*낳|임신', re.IGNORECASE),
        '출생신고 가족관계증명 출산',
        '출산지원금 출산축하금 부모급여',
    ),
    (
        re.compile('전입|이사\\s*(?:갈|해|했|예정|할|가|갔|합니다)|이사\\s*가요', re.IGNORECASE),
        '전입신고 주민등록 전입',
        '이사 전입 지원',
    ),
    (
        re.compile('사망|별세|장례', re.IGNORECASE),
        '사망신고 사망',
        '장례 보조 사망',
    ),
    (
        re.compile('이혼', re.IGNORECASE),
        '이혼신고 가족관계 이혼',
        '이혼 관련 지원',
    ),
    (
        re.compile('입양', re.IGNORECASE),
        '입양신고 입양',
        '입양 지원',
    ),
    (
        re.compile('창업|개업|자영업', re.IGNORECASE),
        '사업자등록 창업',
        '창업 지원 소상공인',
    ),
    (
        re.compile('폐업|휴업|사업\\s*정리', re.IGNORECASE),
        '폐업신고 휴업',
        '폐업 휴업 지원',
    ),
    (
        re.compile('보육|어린이집|육아휴직|양육수당|아이\\s*돌봄|돌봄\\s*서비스', re.IGNORECASE),
        '어린이집 입소 보육 증명',
        '보육료 양육수당 아이돌봄 지원',
    ),
    (
        re.compile('한부모|미혼모|미혼부', re.IGNORECASE),
        '한부모가족 증명 가족관계',
        '한부모 지원 급여 아동양육',
    ),
    (
        re.compile('전세|월세|전월세|임대주택|주거급여|임대차|LH|SH주택|기숙사', re.IGNORECASE),
        '전입 확정일자 주택 임대차 계약',
        '전세자금 주거급여 임대주택 이사 지원',
    ),
    (
        re.compile('취업|구직|이력서|면접|실업|실업급여|고용복지|워크온|고용센터', re.IGNORECASE),
        '구직신고 고용복지센터 취업',
        '취업 지원 실업급여 청년일자리',
    ),
    (
        re.compile('등록금|장학|학자금|대학생|대학교|교육비|학비', re.IGNORECASE),
        '재학증명서 학교 증명 등록',
        '장학금 학자금 대출 등록금 지원',
    ),
    (
        re.compile('외국인|체류|체류자격|비자|유학|출입국|재외동포|귀화', re.IGNORECASE),
        '외국인등록 출입국 체류',
        '외국인 근로 체류 지원 다문화',
    ),
    (
        re.compile('자동차|운전면허|면허|차량|번호판|친환경차|전기차', re.IGNORECASE),
        '자동차등록 면허 운전면허',
        '친환경차 전기차 지원 감면 보조금',
    ),
    (
        re.compile('건강검진|의료급여|진료비|입원|희귀질환|암\\s*검진|산전검진', re.IGNORECASE),
        '진료비 영수증 의료 증명',
        '의료비 지원 건강검진 검진 지원',
    ),
    (
        re.compile('연말정산|종합소득|세금|납세|환급|소득공제|홈택스', re.IGNORECASE),
        '납세증명 소득금액증명 세금',
        '세액공제 환급 감면 지원',
    ),
    (
        re.compile('농업|농민|농지|어업|어민|수산|양식', re.IGNORECASE),
        '농지 농업 신고 어업',
        '농업직불 어업 지원 농민수당',
    ),
    (
        re.compile('보훈|국가유공|상이|순직|유공자|참전|호국|현충', re.IGNORECASE),
        '보훈 증명 유족 확인',
        '보훈 급여 제수당 교육 지원',
    ),
    (
        re.compile('재난|특별재난|수해|가뭄|화재|피해\\s*지원|긴급\\s*지원', re.IGNORECASE),
        '재난신고 피해 확인 공문',
        '재난지원 특별재난 피해지원금',
    ),
    (
        re.compile('에너지|태양광|단열|보일러|난방|전기요금', re.IGNORECASE),
        '에너지 신고 안전점검',
        '에너지 효율 지원 바우처 보조',
    ),
    (
        re.compile('노인|고령|어르신|요양보험|요양\\s*등급|노인일자리|기초연금|경로우대', re.IGNORECASE),
        '요양등급 노인 복지 증명',
        '노인 일자리 기초연금 요양급여 지원',
    ),
    (
        re.compile('발달장애|장애인복지|활동지원|특수교육|보조기기|장애\\s*수당|등록\\s*장애|중증\\s*장애', re.IGNORECASE),
        '장애인등록 보조기기 증명',
        '장애인 활동지원 수당 복지',
    ),
    (
        re.compile('성폭력|스토킹|가정폭력|교제폭력|디지털\\s*성범죄|피해자\\s*지원|신변\\s*보호', re.IGNORECASE),
        '피해자 지원 신고 상담',
        '피해자 지원 긴급주거 의료 법률',
    ),
    (
        re.compile('퇴직금|임금체불|근로감독|직장\\s*내\\s*괴롭힘|산재|산업\\s*재해|고용보험', re.IGNORECASE),
        '근로감독 임금체불 신고 산재',
        '산재보험 요양급여 휴업급여 실업급여',
    ),
    (
        re.compile('국민연금|퇴직연금|개인연금|노후\\s*준비', re.IGNORECASE),
        '국민연금 납부 확인',
        '국민연금 수급 노후 지원',
    ),
    (
        re.compile('상속|유언|유증|상속세|증여|증여세', re.IGNORECASE),
        '상속 가족관계증명 등록',
        '상속세 증여세 세액 공제',
    ),
    (
        re.compile('다자녀|세\\s*자녀|3\\s*자녀|셋째|둘째\\s*이상', re.IGNORECASE),
        '다자녀 증명 가족관계',
        '다자녀 양육 지원 수당',
    ),
    (
        re.compile('청소년|학교폭력|왕따|학폭', re.IGNORECASE),
        '청소년 상담 학교폭력 신고',
        '청소년 지원 심리 복지',
    ),
    (
        re.compile('반려동물|반려견|반려묘|동물등록|유기견|유기묘|펫', re.IGNORECASE),
        '동물등록 반려동물 신고',
        '유기동물 중성화 지원',
    ),
    (
        re.compile('건축허가|가설건축|용도변경|불법건축|이행강제|건축신고', re.IGNORECASE),
        '건축허가 인허가 신고',
        '주택 개조 지원 보조',
    ),
    (
        re.compile('환불|소비자\\s*분쟁|피해\\s*구제|불공정\\s*약관|리콜|멀티\\s*레벨', re.IGNORECASE),
        '소비자분쟁 조정 피해구제',
        '소비자 지원 피해보상',
    ),
    (
        re.compile('입대|군\\s*복무|전역|예비군|상근예비역|제대\\s*군인|장병|ROTC|병역', re.IGNORECASE),
        '병적증명 전역예정확인',
        '군인 제대군인 지원 장병',
    ),
    (
        re.compile('산후조리|산후\\s*도우미|산모\\s*신생아', re.IGNORECASE),
        '출생신고 산후 보건',
        '산후조리비 산모신생아 건강관리 지원',
    ),
    (
        re.compile('식품위생|영업신고|위생교육|HACCP|급식|유통기한', re.IGNORECASE),
        '식품위생 영업신고 허가',
        '소상공인 식품 위생 지원',
    ),
    (
        re.compile('체육관|수영장|생활체육|국민체력|헬스장', re.IGNORECASE),
        '체육시설 이용 신청',
        '체육 생활체육 지원 감면',
    ),
    (
        re.compile('기초생활|차상위|생계\\s*곤란|저소득층|수급\\s*자|수급가구', re.IGNORECASE),
        '수급자 증명 급여 자격',
        '기초생활수급 차상위 복지급여 지원',
    ),
]

_TOO_GENERIC_ADMIN_TOKEN = re.compile(
    r"^(?:신고|등록|신청|서류|민원|발급|증명)(?:이요|요)?\.?$",
    re.IGNORECASE,
)


def _supervisor_case_context_blob(pr: ParsedUserRequest) -> str:
    """직전 Case 전체 맥락(재질문 문구 포함) — 포괄어 후속 답을 주제에 묶을 때 사용."""
    parts: list[str] = [
        pr.raw_input or "",
        pr.user_request_summary or "",
        pr.service_keyword or "",
    ]
    for q in pr.follow_up_questions or []:
        if q:
            parts.append(str(q))
    return " ".join(parts)


def _life_domain_match(text: str) -> Optional[tuple[str, str]]:
    for pat, c_kw, s_kw in _LIFE_DOMAIN_TRIPLES:
        if pat.search(text or ""):
            return c_kw, s_kw
    return None


def _infer_complaint_service_keyword(user_input: str, previous_request: ParsedUserRequest) -> tuple[Optional[str], bool]:
    """(service_keyword 또는 None, True면 키워드 재질문 필요)"""
    t = (user_input or "").strip()
    blob_prev = _supervisor_case_context_blob(previous_request)
    blob_all = f"{blob_prev} {t}"
    if "창업" in blob_all:
        return "창업", False
    if re.search(r"사업자\s*등록|사업자등록", blob_all):
        return "사업자등록", False
    if "폐업" in blob_all:
        return "폐업신고", False
    if re.search(r"출산|출생|신생아|분만|해산", blob_prev, re.IGNORECASE) and re.search(
        r"^민원|민원\s*(이요|이에요)?$|민원\s*(하고|할래|할게|하자|해)|하고\s*싶.*민원",
        t,
        re.IGNORECASE,
    ):
        return "출생신고", False
    if t in ("민원", "민원이요", "민원이에요"):
        if "창업" in blob_prev:
            return "창업", False
        if re.search(r"출산|출생|신생아", blob_prev, re.IGNORECASE):
            return "출생신고", False
        return None, True
    if re.search(r"민원\s*(하고|할래|할게|하자|해)|하고\s*싶.*민원", t, re.IGNORECASE):
        if re.search(r"출산|출생|신생아", blob_prev, re.IGNORECASE):
            return "출생신고", False
        return None, True
    if _TOO_GENERIC_ADMIN_TOKEN.match(t):
        hit = _life_domain_match(blob_prev)
        if hit:
            return hit[0], False
    if 0 < len(t) <= 32:
        return t, False
    return None, True


def _apply_life_domain_service_keyword_resolution(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """
    (1) 민원/지원 축이 아직 정해지지 않았어도, 생애·상황이 드러나면 service_keyword에 주제 앵커를 채운다.
    (2) COMPLAINT인데 사용자·모델이 '신고' 등 포괄어만 준 경우, 직전 맥락에서 구체 민원명으로 바꾼다.
    """
    text_in = (user_input or "").strip()
    cur = (result.service_keyword or "").strip()
    ds = (result.data_source or "").strip().upper()
    mf = list(result.missing_fields or [])

    # (1) data_source 미정 + 키워드 비어 있음 → 이번 발화에서 주제 추출 (민원·지원 재질문 전에도 검색 축 유지)
    if not cur and (not ds) and "data_source" in mf:
        hit = _life_domain_match(text_in)
        if hit:
            d = result.model_dump()
            d["service_keyword"] = f"{hit[0]} {hit[1]}".strip()
            if "service_keyword" in mf:
                mf2 = [x for x in mf if x != "service_keyword"]
                d["missing_fields"] = mf2
            d["raw_input"] = text_in
            return ParsedUserRequest(**d)
        return result

    # (2) 포괄 행정어 + 직전 맥락의 생애 주제
    if previous_request and ds == "COMPLAINT":
        blob = _supervisor_case_context_blob(previous_request)
        utter_generic = bool(_TOO_GENERIC_ADMIN_TOKEN.match(text_in))
        kw_token = cur.split()[0] if cur else ""
        kw_generic = bool(cur and len(cur) <= 16 and _TOO_GENERIC_ADMIN_TOKEN.match(kw_token))
        if utter_generic or kw_generic:
            hit = _life_domain_match(blob)
            if hit:
                d = result.model_dump()
                d["service_keyword"] = hit[0]
                d["raw_input"] = text_in
                mf2 = [x for x in d.get("missing_fields") or [] if x != "service_keyword"]
                d["missing_fields"] = mf2
                if not mf2:
                    d["follow_up_needed"] = False
                    d["follow_up_questions"] = []
                return ParsedUserRequest(**d)

    return result


def _build_model() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4o-mini", temperature=0.2)


def _build_parser() -> PydanticOutputParser[ParsedUserRequest]:
    return PydanticOutputParser(pydantic_object=ParsedUserRequest)


def _build_prompt(parser: PydanticOutputParser[ParsedUserRequest]) -> ChatPromptTemplate:
    # { }를 이스케이프 (템플릿 변수로 해석 방지) - 시스템 프롬프트와 format_instructions 모두
    def escape_braces(s: str) -> str:
        return s.replace("{", "{{").replace("}", "}}")

    sys_prompt = escape_braces(SUPERVISOR_SYSTEM_PROMPT)
    fmt = escape_braces(parser.get_format_instructions())
    template = f"""{sys_prompt}

{fmt}

이전 케이스 정보:
{{previous_case}}

{{previous_services}}

현재 사용자 발화:
{{user_input}}
"""
    return ChatPromptTemplate.from_template(template)


def _format_previous_services(evidence_pack) -> str:
    """이전 턴에서 제시한 서비스 목록 (선택 감지용)"""
    if not evidence_pack or not evidence_pack.items:
        return "이전에 제시된 서비스 목록: 없음"
    lines = ["이전에 제시된 서비스 목록 (사용자가 선택 시 selected_service_id에 해당 id 지정):"]
    for i, item in enumerate(evidence_pack.items, 1):
        sid = item.service.service_id
        name = item.service.name
        lines.append(f"  {i}. {name} (id: {sid})")
    return "\n".join(lines)


def _birth_dual_path_needed(user_input: str) -> bool:
    """출산·출생 + '뭘 해야 하지' 류면 민원만 단정하지 않도록."""
    text = (user_input or "").strip()
    if not text or not _BIRTH_CONTEXT_RE.search(text):
        return False
    if not _VAGUE_NEXT_STEPS_RE.search(text):
        return False
    c = bool(_EXPLICIT_BIRTH_COMPLAINT_RE.search(text))
    s = bool(_EXPLICIT_BIRTH_SUBSIDY_RE.search(text))
    if c and not s:
        return False
    if s and not c:
        return False
    return True


def _apply_birth_dual_path_reset(user_input: str, result: ParsedUserRequest) -> ParsedUserRequest:
    if not _birth_dual_path_needed(user_input):
        return result
    d = result.model_dump()
    d["data_source"] = None
    d["service_keyword"] = None
    d["service_category"] = None
    d["selected_service_id"] = None
    mf = list(dict.fromkeys([*(d.get("missing_fields") or []), "data_source", "service_keyword"]))
    d["missing_fields"] = mf
    d["follow_up_needed"] = True
    d["follow_up_questions"] = [
        "출생신고·주민등록 같은 민원(서류·행정 절차)이 필요하신가요, 아니면 출산지원금·양육 등 지원·혜택을 알아보시는 건가요?",
    ]
    d["raw_input"] = user_input.strip()
    summ = (d.get("user_request_summary") or "").strip()
    if not summ:
        d["user_request_summary"] = "출산·출생 후 절차 문의로 민원과 지원 구분 확인이 필요한 상태"
    return ParsedUserRequest(**d)


def _apply_subsidy_region_followup_merge(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    presented_service_ids: list[str],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """
    직전 턴이 SUBSIDY + 지역(metropolitan)만 물었는데, 모델이 data_source/키워드를 지우고 민원·지원을 다시 묻는 경우 보정.
    """
    if previous_request is None:
        return result
    if presented_service_ids and _parse_numeric_choice(user_input) is not None:
        return result
    if (previous_request.data_source or "").strip().upper() != "SUBSIDY":
        return result
    if not (previous_request.service_keyword or "").strip():
        return result
    prev_mf = list(previous_request.missing_fields or [])
    if "region.metropolitan" not in prev_mf:
        return result
    if "data_source" in prev_mf:
        return result

    cur_ds = (result.data_source or "").strip().upper()
    cur_kw = (result.service_keyword or "").strip()
    if cur_ds == "SUBSIDY" and cur_kw:
        return result

    d = result.model_dump()
    d["data_source"] = "SUBSIDY"
    d["service_keyword"] = previous_request.service_keyword
    d["service_category"] = previous_request.service_category
    if previous_request.intent:
        d["intent"] = previous_request.intent
    if d.get("region") is None and previous_request.region is not None:
        d["region"] = previous_request.region.model_dump()
    elif isinstance(d.get("region"), dict):
        cr = dict(d["region"])
        if previous_request.region is not None:
            pr = previous_request.region.model_dump()
            if not cr.get("metropolitan") and pr.get("metropolitan"):
                cr["metropolitan"] = pr["metropolitan"]
            if not cr.get("district") and pr.get("district"):
                cr["district"] = pr["district"]
        d["region"] = cr
    if d.get("user_profile") is None and previous_request.user_profile is not None:
        d["user_profile"] = previous_request.user_profile.model_dump()

    mf = [x for x in prev_mf if x != "region.metropolitan"]
    for x in d.get("missing_fields") or []:
        if x in ("data_source", "service_keyword", "region.metropolitan"):
            continue
        if x not in mf:
            mf.append(x)
    d["missing_fields"] = list(dict.fromkeys(mf))

    metro = None
    if isinstance(d.get("region"), dict):
        metro = d["region"].get("metropolitan")
    if (metro or "").strip():
        if not d["missing_fields"]:
            d["follow_up_needed"] = False
            d["follow_up_questions"] = []
        else:
            d["follow_up_needed"] = True
            if not d.get("follow_up_questions"):
                d["follow_up_questions"] = []
    else:
        d["follow_up_needed"] = True
        if not d.get("follow_up_questions"):
            d["follow_up_questions"] = ["거주 지역이 어디신가요? (예: 서울, 경기)"]
    d["selected_service_id"] = None
    d["raw_input"] = user_input.strip()
    # 지역만 묻던 턴에서 subsidy_persona 유지
    if previous_request.subsidy_persona is not None:
        if d.get("subsidy_persona") is None:
            d["subsidy_persona"] = previous_request.subsidy_persona.model_dump()
        elif isinstance(d.get("subsidy_persona"), dict):
            spp = previous_request.subsidy_persona.model_dump()
            cur = dict(d["subsidy_persona"])
            if cur.get("registered_disability") is None:
                cur["registered_disability"] = spp.get("registered_disability")
            if cur.get("multicultural_family") is None:
                cur["multicultural_family"] = spp.get("multicultural_family")
            d["subsidy_persona"] = cur
    return ParsedUserRequest(**d)


def _subsidy_persona_context_blob(pr: ParsedUserRequest) -> str:
    parts: list[str] = [
        pr.raw_input or "",
        pr.user_request_summary or "",
        pr.service_keyword or "",
    ]
    if pr.user_profile and pr.user_profile.special_conditions:
        parts.extend(str(x) for x in pr.user_profile.special_conditions if x)
    return " ".join(parts)


def _infer_subsidy_persona_fields(result: ParsedUserRequest) -> SubsidyPersonaGates:
    cur = result.subsidy_persona
    rd = cur.registered_disability if cur else None
    mc = cur.multicultural_family if cur else None
    blob = _subsidy_persona_context_blob(result)
    sc = (
        [str(x).strip() for x in result.user_profile.special_conditions if str(x).strip()]
        if result.user_profile
        else []
    )

    # 사용자가 비장애를 분명히 말하면 LLM이 True로 잘못 넣은 경우도 False로 고침
    if _DISABILITY_NEGATION_RE.search(blob):
        rd = False
    elif rd is None and (
        any("장애" in x for x in sc)
        or bool(re.search(r"등록\s*장애|장애인", blob))
    ):
        rd = True

    if mc is None and re.search(
        r"다문화\s*(아니|아님|해당\s*없|아닌|아녀|전\s*아니)",
        blob,
        re.IGNORECASE,
    ):
        mc = False
    if mc is None and ("다문화" in blob or any("다문화" in x for x in sc)):
        mc = True

    return SubsidyPersonaGates(registered_disability=rd, multicultural_family=mc)


def _merge_subsidy_persona_into_keyword_and_profile(result: ParsedUserRequest) -> ParsedUserRequest:
    sp = result.subsidy_persona
    if sp is None:
        return result
    if sp.registered_disability is None and sp.multicultural_family is None:
        return result

    d = result.model_dump()
    kw = (d.get("service_keyword") or "").strip()
    tokens: list[str] = []
    if sp.registered_disability is True:
        if "등록장애인" not in kw:
            tokens.append("등록장애인")
    elif sp.registered_disability is False:
        if "비장애" not in kw.replace(" ", ""):
            tokens.append("비장애")
    if sp.multicultural_family is True:
        if "다문화" not in kw:
            tokens.append("다문화가족")
    elif sp.multicultural_family is False:
        compact_kw = re.sub(r"\s+", "", kw)
        if "일반가구" not in compact_kw and "다문화비해당" not in compact_kw:
            tokens.append("일반가구")

    if tokens:
        d["service_keyword"] = f"{kw} {' '.join(tokens)}".strip()

    up = d.get("user_profile")
    if not isinstance(up, dict):
        up = {
            "age": None,
            "income_bracket": None,
            "family_status": None,
            "special_conditions": [],
        }
    sc = list(up.get("special_conditions") or [])
    if sp.registered_disability is True and not any("장애" in str(s) for s in sc):
        sc.append("등록장애인")
    if sp.registered_disability is False:
        sc = [s for s in sc if s and "장애" not in str(s)]
    if sp.multicultural_family is True and not any("다문화" in str(s) for s in sc):
        sc.append("다문화가족")
    if sp.multicultural_family is False:
        sc = [s for s in sc if s and "다문화" not in str(s)]
    up["special_conditions"] = sc
    d["user_profile"] = up
    d["raw_input"] = (d.get("raw_input") or "").strip() or result.raw_input
    return ParsedUserRequest(**d)


def _apply_subsidy_persona_short_reply(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    if previous_request is None:
        return result
    if (previous_request.data_source or "").strip().upper() != "SUBSIDY":
        return result
    prev_mf = list(previous_request.missing_fields or [])
    need_rd = "subsidy_persona.registered_disability" in prev_mf
    need_mc = "subsidy_persona.multicultural_family" in prev_mf
    if not need_rd and not need_mc:
        return result

    text = (user_input or "").strip()
    if not text:
        return result

    d = result.model_dump()
    sp_obj = result.subsidy_persona
    sp = sp_obj.model_dump() if sp_obj else {"registered_disability": None, "multicultural_family": None}

    if need_rd and sp.get("registered_disability") is None:
        if re.search(
            r"비\s*장애|장애\s*(아니|없|무)|해당\s*없|아니요|아님|전\s*아니|일반(\s*인)?",
            text,
            re.IGNORECASE,
        ):
            sp["registered_disability"] = False
        elif re.search(
            r"등록\s*장애|장애인|장애\s*있|해당\s*돼|맞아|맞습니다|^네\b|예\b",
            text,
            re.IGNORECASE,
        ):
            sp["registered_disability"] = True

    if need_mc and sp.get("multicultural_family") is None:
        if re.search(
            r"다문화\s*(아니|아님|해당\s*없|없)|아니요|일반\s*가구",
            text,
            re.IGNORECASE,
        ) and not re.search(r"다문화\s*맞|다문화\s*해당", text, re.IGNORECASE):
            sp["multicultural_family"] = False
        elif re.search(r"다문화", text, re.IGNORECASE) and not re.search(
            r"다문화\s*(아니|아님|해당\s*없)",
            text,
            re.IGNORECASE,
        ):
            sp["multicultural_family"] = True

    d["subsidy_persona"] = sp
    mf = list(d.get("missing_fields") or [])
    if sp.get("registered_disability") is not None:
        mf = [x for x in mf if x != "subsidy_persona.registered_disability"]
    if sp.get("multicultural_family") is not None:
        mf = [x for x in mf if x != "subsidy_persona.multicultural_family"]
    d["missing_fields"] = list(dict.fromkeys(mf))
    if not d["missing_fields"]:
        d["follow_up_needed"] = False
        d["follow_up_questions"] = []
    d["raw_input"] = text
    return ParsedUserRequest(**d)


def _ensure_subsidy_persona_followup(
    result: ParsedUserRequest,
    *,
    user_input: str = "",
    presented_service_ids: Optional[List[str]] = None,
) -> ParsedUserRequest:
    """SUBSIDY·지역·키워드가 준비된 뒤 장애/다문화 여부를 같은 단계에서 확정."""
    if (result.data_source or "").strip().upper() != "SUBSIDY":
        return result
    if (result.selected_service_id or "").strip():
        return result
    if presented_service_ids and len(presented_service_ids) >= 2:
        if _parse_candidate_index_from_utterance(user_input) is not None:
            return result

    mf0 = list(result.missing_fields or [])
    if "data_source" in mf0 or "service_keyword" in mf0:
        return result
    if "region.metropolitan" in mf0:
        return result

    metro = (result.region.metropolitan if result.region else None) or ""
    if not str(metro).strip():
        return result
    if not (result.service_keyword or "").strip():
        return result

    inferred = _infer_subsidy_persona_fields(result)
    d = result.model_dump()
    d["subsidy_persona"] = inferred.model_dump()

    rd, mc = inferred.registered_disability, inferred.multicultural_family
    mf = list(d.get("missing_fields") or [])
    qs = list(d.get("follow_up_questions") or [])

    persona_q = (
        "맞춤 지원을 찾기 위해 여쭙겠습니다. ① 등록 장애인(장애 관련 지원 대상)에 해당하시나요? "
        "② 다문화가구에 해당하시나요? (예: 둘 다 해당 없음 / 장애 해당·다문화 아님)"
    )

    need_rd = rd is None
    need_mc = mc is None
    if not need_rd and not need_mc:
        mf = [x for x in mf if x not in ("subsidy_persona.registered_disability", "subsidy_persona.multicultural_family")]
        d["missing_fields"] = list(dict.fromkeys(mf))
        if not mf:
            d["follow_up_needed"] = False
            d["follow_up_questions"] = []
        out = ParsedUserRequest(**d)
        return _merge_subsidy_persona_into_keyword_and_profile(out)

    if need_rd and "subsidy_persona.registered_disability" not in mf:
        mf.append("subsidy_persona.registered_disability")
    if need_mc and "subsidy_persona.multicultural_family" not in mf:
        mf.append("subsidy_persona.multicultural_family")
    d["missing_fields"] = list(dict.fromkeys(mf))
    d["follow_up_needed"] = True
    if persona_q not in qs:
        qs.append(persona_q)
    d["follow_up_questions"] = qs
    return ParsedUserRequest(**d)


def _apply_data_source_clarification_reply(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    presented_service_ids: list[str],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """직전 턴 missing_fields에 data_source(민원/지원 확인)가 있을 때 짧은 답을 COMPLAINT/SUBSIDY로 확정."""
    if previous_request is None:
        return result
    if presented_service_ids and _parse_numeric_choice(user_input) is not None:
        return result
    prev_mf = list(previous_request.missing_fields or [])
    if "data_source" not in prev_mf:
        return result
    if (previous_request.data_source or "").strip():
        return result

    text = (user_input or "").strip()
    if not text:
        return result
    text_m = _normalize_routing_typos(text)

    c_hit = bool(_DS_CLAR_COMPLAINT_RE.search(text_m))
    s_hit = bool(_DS_CLAR_SUBSIDY_RE.search(text_m))
    if c_hit and s_hit:
        return result
    if not c_hit and not s_hit:
        return result

    d = result.model_dump()
    if s_hit:
        d["data_source"] = "SUBSIDY"
        kw = (d.get("service_keyword") or "").strip()
        if not kw:
            if re.search(r"지원금", text_m):
                kw = "지원금"
            elif re.search(r"혜택|복지|바우처", text_m):
                kw = "혜택"
            else:
                kw = "지원"
        d["service_keyword"] = kw
        if not d.get("intent") or d.get("intent") == "기타":
            d["intent"] = "서비스조회"
        mf: list[str] = [x for x in d.get("missing_fields") or [] if x not in ("data_source", "service_keyword")]
        metro = None
        if isinstance(d.get("region"), dict):
            metro = d["region"].get("metropolitan")
        if not (metro or "").strip():
            mf = list(dict.fromkeys([*mf, "region.metropolitan"]))
            d["follow_up_needed"] = True
            d["follow_up_questions"] = ["거주 지역이 어디신가요? (예: 서울, 경기)"]
        else:
            if not mf:
                d["follow_up_needed"] = False
                d["follow_up_questions"] = []
            else:
                d["follow_up_needed"] = True
                if not d.get("follow_up_questions"):
                    d["follow_up_questions"] = []
        d["missing_fields"] = mf
        d["selected_service_id"] = None
        d["raw_input"] = user_input.strip()
        return ParsedUserRequest(**d)

    d["data_source"] = "COMPLAINT"
    if not d.get("intent") or d.get("intent") == "기타":
        d["intent"] = "서비스조회"

    kw, need_kw_fu = _infer_complaint_service_keyword(user_input, previous_request)
    mf = [x for x in d.get("missing_fields") or [] if x != "data_source"]
    if kw:
        d["service_keyword"] = kw
        mf = [x for x in mf if x != "service_keyword"]
    else:
        d["service_keyword"] = None
        mf = list(dict.fromkeys([*mf, "service_keyword"]))

    d["missing_fields"] = list(dict.fromkeys(mf))
    if need_kw_fu or "service_keyword" in d["missing_fields"]:
        d["follow_up_needed"] = True
        d["follow_up_questions"] = [
            "어떤 민원이나 서류(예: 사업자등록, 등본, 특정 신고)를 찾으시는지 알려주세요.",
        ]
    else:
        if not d["missing_fields"]:
            d["follow_up_needed"] = False
            d["follow_up_questions"] = []
        else:
            d["follow_up_needed"] = True
            if not d.get("follow_up_questions"):
                d["follow_up_questions"] = []
    d["selected_service_id"] = None
    d["raw_input"] = user_input.strip()
    return ParsedUserRequest(**d)


def _evidence_top_suggests_disability_childbirth(evidence_pack: Optional[EvidencePack]) -> bool:
    """직전 검색 1순위가 등록장애인·출산 결합 사업처럼 보이면 일반 출산 키워드로 좁힐지 판단."""
    if evidence_pack is None or not evidence_pack.items:
        return False
    svc = evidence_pack.items[0].service
    parts = [
        svc.name or "",
        svc.service_summary or "",
        svc.support_target or "",
        svc.eligibility_requirements or "",
    ]
    text = " ".join(parts)
    if "등록장애인" not in text:
        return False
    return "출산" in text or "출산가구" in text


def _apply_disability_negation_clear_selection(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    previous_evidence_pack: Optional[EvidencePack],
    presented_service_ids: list[str],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """
    사용자가 비장애임을 밝힌 경우: 상세 고정(selected_service_id) 해제 또는 후보만 보던 단계에서 재검색 유도.
    (후보 목록만 있고 번호 선택 전이어도 Knowledge 필터·쿼리가 먹도록 동일하게 정리)
    """
    if previous_request is None:
        return result
    if not _DISABILITY_NEGATION_RE.search(user_input or ""):
        return result
    if (previous_request.data_source or "").strip().upper() != "SUBSIDY":
        return result

    had_selection = bool((previous_request.selected_service_id or "").strip())
    had_presented_list = bool(presented_service_ids) or bool(
        previous_evidence_pack and previous_evidence_pack.items
    )
    if not had_selection and not had_presented_list:
        return result

    d = result.model_dump()
    d["selected_service_id"] = None
    d["intent"] = "서비스조회"
    d["follow_up_needed"] = False
    d["follow_up_questions"] = []
    mf = [
        x
        for x in (d.get("missing_fields") or [])
        if x not in ("user_profile", "selected_service_id")
    ]
    d["missing_fields"] = list(dict.fromkeys(mf))

    up = d.get("user_profile")
    if isinstance(up, dict):
        up = dict(up)
        sc = [c for c in (up.get("special_conditions") or []) if c and "장애" not in str(c)]
        up["special_conditions"] = sc
        d["user_profile"] = up

    d["data_source"] = "SUBSIDY"

    prev_blob = f"{previous_request.user_request_summary or ''} {previous_request.raw_input or ''}"
    kw_cur = (d.get("service_keyword") or "").strip()
    kw_prev = (previous_request.service_keyword or "").strip()
    generic_kw = kw_cur in ("지원금", "지원", "혜택", "보조금") or kw_prev in (
        "지원금",
        "지원",
        "혜택",
        "보조금",
    )
    if _evidence_top_suggests_disability_childbirth(previous_evidence_pack) or (
        generic_kw and ("출산" in prev_blob or "신생아" in prev_blob)
    ):
        d["service_keyword"] = "출산지원금"
    else:
        d["service_keyword"] = (kw_cur or kw_prev or "").strip() or "지원금"

    summ = (d.get("user_request_summary") or "").strip()
    tag = "비등록장애인·일반 출산가구 기준 재탐색"
    if tag not in summ and "비장애" not in summ:
        d["user_request_summary"] = (
            f"{summ} ({tag})".strip() if summ else "비장애 조건으로 출산·지원 관련 제도 재탐색 요청"
        )

    d["raw_input"] = user_input.strip()
    mc_val = None
    if result.subsidy_persona is not None:
        mc_val = result.subsidy_persona.multicultural_family
    elif previous_request.subsidy_persona is not None:
        mc_val = previous_request.subsidy_persona.multicultural_family
    d["subsidy_persona"] = SubsidyPersonaGates(
        registered_disability=False,
        multicultural_family=mc_val,
    ).model_dump()
    return ParsedUserRequest(**d)


def _explicit_subsidy_axis(text: str) -> bool:
    t = (text or "").strip()
    if not t or _NEGATED_SUBSIDY_AXIS_RE.search(t):
        return False
    return bool(_EXPLICIT_SUBSIDY_AXIS_RE.search(t))


def _explicit_complaint_axis(text: str) -> bool:
    return bool(_EXPLICIT_COMPLAINT_AXIS_RE.search((text or "").strip()))


def _user_text_supports_service_keyword_evidence(text: str, keyword: str) -> bool:
    """이번 발화에 keyword(프로그램명·업무명)를 직접 언급한 흔적이 있는지."""
    if not (text or "").strip() or not (keyword or "").strip():
        return False
    t = text.strip()
    k = keyword.strip()
    if k in t:
        return True
    for part in re.split(r"[\s,，·/]+", k):
        p = part.strip()
        if len(p) >= 2 and p in t:
            return True
    return False


# 축만 바꾼 짧은 발화와 구체 업무가 섞인 경우 구분 (전자만 직전 SUBSIDY 키워드 폐기)
_SUBSIDY_TO_COMPLAINT_AXIS_ONLY_SHORT = re.compile(
    r"^(?:이제\s*)?민원(?:\s*(?:이요|이에요|으로|쪽|할게|할래|해\s*볼게))?$|"
    r"^민원(?:\s*(?:이요|이에요|으로|쪽))?$|"
    r"이제\s*민원|민원으로",
    re.IGNORECASE,
)
_COMPLAINT_CONCRETE_TOPIC_IN_UTTERANCE_RE = re.compile(
    r"(출생|출산|신생아|등본|초본|가족관계|혼인|이혼|전입|사업자|폐업|휴업|창업|"
    r"사전교육|이민|외국인|체류|등록증|신고|증명|인감|주민등록|발급|열람|떼\s*어)",
    re.IGNORECASE,
)


def _subsidy_complaint_pivot_should_drop_carried_keyword(text: str, cur_kw: str, prev_kw: str) -> bool:
    """SUBSIDY→COMPLAINT에서 모델/세션이 안고 온 검색어를 버릴지(생애도메인·재질문으로 넘길지)."""
    t = (text or "").strip()
    if not t or not _explicit_complaint_axis(t):
        return False
    if _user_text_supports_service_keyword_evidence(t, cur_kw) or _user_text_supports_service_keyword_evidence(
        t, prev_kw
    ):
        return False
    long_carry = (len((cur_kw or "").strip()) >= 18) or (len((prev_kw or "").strip()) >= 18)
    short_pivot = bool(_SUBSIDY_TO_COMPLAINT_AXIS_ONLY_SHORT.search(t)) or (len(t) <= 20)
    concrete_in_utterance = bool(_COMPLAINT_CONCRETE_TOPIC_IN_UTTERANCE_RE.search(t))
    if long_carry:
        return True
    if short_pivot and not concrete_in_utterance:
        return True
    return False


def _topic_shift_reset_needed(user_input: str, previous_request: Optional[ParsedUserRequest]) -> bool:
    """이전에 라우팅된 source가 있는데, 사용자가 방향 전환만 말하고 새 축을 정하지 않은 경우."""
    if previous_request is None or not (previous_request.data_source or "").strip():
        return False
    text = (user_input or "").strip()
    if not text or not _TOPIC_SWITCH_RE.search(text):
        return False
    # "다른 거 할래" 류는 민원/지원 재확인이 아니라 구체 업무(service_keyword)부터 묻는 전용 경로로 처리
    if _OTHER_TOPIC_COLLOQUIAL_RE.search(text):
        return False
    has_complaint = bool(_COMPLAINT_LEAD_RE.search(text) or _explicit_complaint_axis(text))
    has_subsidy = bool(_SUBSIDY_LEAD_RE.search(text) or _explicit_subsidy_axis(text))
    if has_complaint and not has_subsidy:
        return False
    if has_subsidy and not has_complaint:
        return False
    return True


def _apply_topic_shift_reset(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """모델이 이전 SUBSIDY/COMPLAINT를 이어받은 경우 보정: data_source·키워드 재질문."""
    if not _topic_shift_reset_needed(user_input, previous_request):
        return result
    d = result.model_dump()
    d["data_source"] = None
    d["service_keyword"] = None
    d["service_category"] = None
    d["selected_service_id"] = None
    d["subsidy_persona"] = {"registered_disability": None, "multicultural_family": None}
    d["missing_fields"] = list(
        dict.fromkeys([*(d.get("missing_fields") or []), "data_source", "service_keyword"])
    )
    d["follow_up_needed"] = True
    d["follow_up_questions"] = [
        "서류 발급·신고 같은 민원(행정 처리)을 찾으시는지, 지원금·복지 혜택을 찾으시는지 알려주시면 이어서 도와드리겠습니다.",
    ]
    if previous_request:
        if d.get("region") is None and previous_request.region is not None:
            d["region"] = previous_request.region.model_dump()
        elif isinstance(d.get("region"), dict) and previous_request.region is not None:
            pr = previous_request.region.model_dump()
            cr = dict(d["region"])
            if not cr.get("metropolitan") and pr.get("metropolitan"):
                cr["metropolitan"] = pr["metropolitan"]
            if not cr.get("district") and pr.get("district"):
                cr["district"] = pr["district"]
            d["region"] = cr
        if d.get("user_profile") is None and previous_request.user_profile is not None:
            d["user_profile"] = previous_request.user_profile.model_dump()
    d["raw_input"] = user_input.strip()
    base_summary = (d.get("user_request_summary") or "").strip()
    if not base_summary:
        d["user_request_summary"] = "주제 전환으로 민원(행정)·지원(복지) 구분 재확인이 필요한 상태"
    return ParsedUserRequest(**d)


def _apply_cross_axis_switch_carry(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    presented_service_ids: list[str],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """
    직전 턴이 COMPLAINT/SUBSIDY인데, 이번 발화에서 상대 축으로 **분명히** 전환한 경우:
    data_source·service_keyword를 비우지 않고 이전 업무 키워드를 지원/민원 검색 맥락으로 이어 받는다.
    (출생신고 민원 → '지원 찾아볼래' 등 일반 시나리오)
    """
    if previous_request is None:
        return result
    if presented_service_ids and _parse_numeric_choice(user_input) is not None:
        return result
    text = (user_input or "").strip()
    if not text:
        return result

    prev_ds = (previous_request.data_source or "").strip().upper()
    s_ax = _explicit_subsidy_axis(text)
    c_ax = _explicit_complaint_axis(text)

    # COMPLAINT → SUBSIDY
    if prev_ds == "COMPLAINT" and s_ax and not c_ax:
        d = result.model_dump()
        d["data_source"] = "SUBSIDY"
        d["selected_service_id"] = None
        d["service_category"] = None
        if not d.get("intent") or d.get("intent") == "기타":
            d["intent"] = "서비스조회"

        prev_kw = (previous_request.service_keyword or "").strip()
        cur_kw = (d.get("service_keyword") or "").strip()
        subsidy_in_text = bool(
            re.search(
                r"지원금|보조금|바우처|혜택|복지|수당|양육|출산\s*지원|청년\s*지원|장애인\s*지원",
                text,
                re.IGNORECASE,
            )
        )
        vague_kw = cur_kw in ("", "지원", "혜택", "복지")
        if cur_kw and (not vague_kw or subsidy_in_text):
            new_kw = cur_kw
        elif prev_kw:
            new_kw = f"{prev_kw} 지원"
        else:
            new_kw = "지원"
        d["service_keyword"] = new_kw

        if d.get("region") is None and previous_request.region is not None:
            d["region"] = previous_request.region.model_dump()
        elif isinstance(d.get("region"), dict) and previous_request.region is not None:
            pr = previous_request.region.model_dump()
            cr = dict(d["region"])
            if not cr.get("metropolitan") and pr.get("metropolitan"):
                cr["metropolitan"] = pr["metropolitan"]
            if not cr.get("district") and pr.get("district"):
                cr["district"] = pr["district"]
            d["region"] = cr
        if d.get("user_profile") is None and previous_request.user_profile is not None:
            d["user_profile"] = previous_request.user_profile.model_dump()

        mf = [x for x in (d.get("missing_fields") or []) if x not in ("data_source", "service_keyword")]
        metro = None
        if isinstance(d.get("region"), dict):
            metro = d["region"].get("metropolitan")
        if not (metro or "").strip():
            mf = list(dict.fromkeys([*mf, "region.metropolitan"]))
            d["follow_up_needed"] = True
            d["follow_up_questions"] = ["거주 지역이 어디신가요? (예: 서울, 경기)"]
        else:
            if not mf:
                d["follow_up_needed"] = False
                d["follow_up_questions"] = []
            else:
                d["follow_up_needed"] = True
                if not d.get("follow_up_questions"):
                    d["follow_up_questions"] = []
        d["missing_fields"] = mf
        d["raw_input"] = user_input.strip()
        summ = (d.get("user_request_summary") or "").strip()
        if not summ:
            d["user_request_summary"] = "이전 민원 주제에 이어 지원·혜택을 찾는 요청"
        return ParsedUserRequest(**d)

    # SUBSIDY → COMPLAINT (동일 주제 축만 이어받기; 키워드는 모델/발화 우선)
    if prev_ds == "SUBSIDY" and c_ax and not s_ax:
        d = result.model_dump()
        d["data_source"] = "COMPLAINT"
        d["selected_service_id"] = None
        d["service_category"] = None
        if not d.get("intent") or d.get("intent") == "기타":
            d["intent"] = "서비스조회"

        prev_kw = (previous_request.service_keyword or "").strip()
        cur_kw = (d.get("service_keyword") or "").strip()
        blob = _supervisor_case_context_blob(previous_request)
        ev_cur = _user_text_supports_service_keyword_evidence(text, cur_kw) if cur_kw else False
        ev_prev = _user_text_supports_service_keyword_evidence(text, prev_kw) if prev_kw else False
        axis_only_pivot = _subsidy_complaint_pivot_should_drop_carried_keyword(text, cur_kw, prev_kw)

        if axis_only_pivot:
            hit = _life_domain_match(f"{blob} {text}")
            if hit:
                d["service_keyword"] = hit[0]
                mf = [x for x in (d.get("missing_fields") or []) if x not in ("data_source", "service_keyword")]
            else:
                d["service_keyword"] = None
                mf = list(
                    dict.fromkeys([*(d.get("missing_fields") or []), "service_keyword"])
                )
        elif ev_cur and cur_kw:
            d["service_keyword"] = cur_kw
            mf = [x for x in (d.get("missing_fields") or []) if x not in ("data_source",)]
        elif ev_prev and prev_kw:
            d["service_keyword"] = prev_kw
            mf = [x for x in (d.get("missing_fields") or []) if x not in ("data_source", "service_keyword")]
        elif cur_kw:
            d["service_keyword"] = cur_kw
            mf = [x for x in (d.get("missing_fields") or []) if x not in ("data_source",)]
        elif prev_kw:
            d["service_keyword"] = prev_kw
            mf = [x for x in (d.get("missing_fields") or []) if x not in ("data_source", "service_keyword")]
        else:
            d["service_keyword"] = None
            mf = list(
                dict.fromkeys([*(d.get("missing_fields") or []), "service_keyword"])
            )

        mf = [x for x in mf if x != "region.metropolitan"]
        d["missing_fields"] = list(dict.fromkeys(mf))

        if d.get("region") is None and previous_request.region is not None:
            d["region"] = previous_request.region.model_dump()
        elif isinstance(d.get("region"), dict) and previous_request.region is not None:
            pr = previous_request.region.model_dump()
            cr = dict(d["region"])
            if not cr.get("metropolitan") and pr.get("metropolitan"):
                cr["metropolitan"] = pr["metropolitan"]
            if not cr.get("district") and pr.get("district"):
                cr["district"] = pr["district"]
            d["region"] = cr
        if d.get("user_profile") is None and previous_request.user_profile is not None:
            d["user_profile"] = previous_request.user_profile.model_dump()

        if "service_keyword" in d["missing_fields"]:
            d["follow_up_needed"] = True
            d["follow_up_questions"] = [
                "어떤 민원이나 서류(예: 사업자등록, 등본, 특정 신고)를 찾으시는지 알려주세요.",
            ]
        elif not d["missing_fields"]:
            d["follow_up_needed"] = False
            d["follow_up_questions"] = []
        else:
            d["follow_up_needed"] = True
            if not d.get("follow_up_questions"):
                d["follow_up_questions"] = []
        d["raw_input"] = user_input.strip()
        summ = (d.get("user_request_summary") or "").strip()
        if not summ:
            d["user_request_summary"] = "이전 지원 주제에 이어 민원(행정·서류)을 찾는 요청"
        return ParsedUserRequest(**d)

    return result


def _apply_other_topic_colloquial_service_keyword_first(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    presented_service_ids: list[str],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """
    '다른 거 할래' 류: 민원/지원을 다시 묻기보다,
    이미 진행 중이던 data_source(COMPLAINT/SUBSIDY) 안에서 **구체 업무(service_keyword)**를 먼저 묻는다.
    (data_source가 아직 없으면 키워드/업무 설명을 먼저 받고, 다음 턴에서 라우팅해도 됨.)
    """
    if previous_request is None:
        return result
    if presented_service_ids and _parse_numeric_choice(user_input) is not None:
        return result
    if not _OTHER_TOPIC_COLLOQUIAL_RE.search(user_input or ""):
        return result

    d = result.model_dump()
    prev_ds = (previous_request.data_source or "").strip().upper()
    if prev_ds in ("COMPLAINT", "SUBSIDY"):
        d["data_source"] = prev_ds
    else:
        d["data_source"] = None

    d["service_keyword"] = None
    d["service_category"] = None
    d["selected_service_id"] = None
    d["intent"] = "서비스조회"
    d["missing_fields"] = ["service_keyword"]
    d["follow_up_needed"] = True

    if prev_ds == "COMPLAINT":
        d["follow_up_questions"] = [
            "어떤 민원이나 서류(예: 사업자등록, 등본, 창업·신고)를 찾으시는지 알려주세요.",
        ]
        d["user_request_summary"] = "다른 민원·서류로 전환: 구체 업무 키워드 확인 필요"
    elif prev_ds == "SUBSIDY":
        d["follow_up_questions"] = [
            "어떤 지원·혜택을 찾으시는지 알려주세요. (예: 출산지원금, 청년, 보육, 바우처)",
        ]
        d["user_request_summary"] = "다른 지원·혜택으로 전환: 검색 키워드 확인 필요"
    else:
        d["missing_fields"] = list(dict.fromkeys([*d["missing_fields"], "data_source"]))
        d["follow_up_questions"] = [
            "새로 어떤 일을 찾으시는지 구체적으로 알려주세요. (예: 출산지원금, 사업자등록, 등본 등)",
        ]
        d["user_request_summary"] = "다른 업무로 전환: 구체 요청 확인 후 민원/지원 구분"

    # 지역만 유지 — 페르소나·키워드·선택 등 이전 주제 잔재 제거 (검색/후보가 꼬이지 않게)
    if previous_request.region is not None:
        if d.get("region") is None:
            d["region"] = previous_request.region.model_dump()
        elif isinstance(d.get("region"), dict):
            pr = previous_request.region.model_dump()
            cr = dict(d["region"])
            if not cr.get("metropolitan") and pr.get("metropolitan"):
                cr["metropolitan"] = pr["metropolitan"]
            if not cr.get("district") and pr.get("district"):
                cr["district"] = pr["district"]
            d["region"] = cr
    d["user_profile"] = ParsedUserProfile().model_dump()
    d["applicant_type"] = None
    d["preferred_method"] = None
    d["subsidy_persona"] = {"registered_disability": None, "multicultural_family": None}

    d["raw_input"] = user_input.strip()
    return ParsedUserRequest(**d)


_GENERIC_SUBSIDY_SERVICE_KEYWORDS = frozenset(
    {"지원", "지원금", "혜택", "복지", "보조금", "바우처", "복지혜택"}
)
_GENERIC_SUBSIDY_SERVICE_KEYWORDS_CANON = frozenset(
    {re.sub(r"\s+", "", x.lower()) for x in _GENERIC_SUBSIDY_SERVICE_KEYWORDS}
)


def _is_generic_subsidy_service_keyword(kw: Optional[str]) -> bool:
    raw = (kw or "").strip()
    if not raw:
        return True
    compact = re.sub(r"\s+", "", raw.lower())
    if compact in _GENERIC_SUBSIDY_SERVICE_KEYWORDS_CANON:
        return True
    parts = [p for p in re.split(r"\s+", raw) if p.strip()]
    if not parts:
        return True
    return all(re.sub(r"\s+", "", p.lower()) in _GENERIC_SUBSIDY_SERVICE_KEYWORDS_CANON for p in parts)


def _profile_chunks_for_subsidy_keyword(
    profile: Optional[ParsedUserProfile],
) -> list[str]:
    if profile is None:
        return []
    out: list[str] = []
    ib = (profile.income_bracket or "").strip()
    if ib:
        if "기초" in ib or "생활수급" in ib or "수급자" in ib:
            out.append("기초생활수급")
        elif "차상위" in ib:
            out.append("차상위")
        elif len(ib) <= 32:
            out.append(ib)
    fs = (profile.family_status or "").strip()
    if fs and len(fs) <= 28:
        out.append(fs)
    for sc in profile.special_conditions or []:
        s = (sc or "").strip()
        if s and len(s) <= 24 and s not in out:
            out.append(s)
    if profile.age is not None and 0 < profile.age < 120:
        # 너무 일반적인 숫자만으로 키워드를 망치지 않음 — 특수조건·소득이 없을 때만
        pass
    dedup: list[str] = []
    seen: set[str] = set()
    for x in out:
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    return dedup


def _infer_concrete_subsidy_service_keyword(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    result: ParsedUserRequest,
) -> Optional[str]:
    """포괄어(지원금 등) 대신 프로필·요약·이전 턴에서 구체 검색어 추출."""
    chunks: list[str] = []
    for pr in (result.user_profile, previous_request.user_profile if previous_request else None):
        chunks.extend(_profile_chunks_for_subsidy_keyword(pr))

    blob = " ".join(
        x
        for x in (
            user_input,
            result.raw_input,
            result.user_request_summary,
            previous_request.raw_input if previous_request else None,
            previous_request.user_request_summary if previous_request else None,
        )
        if x
    )
    if previous_request:
        blob = f"{blob} {_supervisor_case_context_blob(previous_request)}".strip()
    if re.search(r"기초\s*생활|생활\s*수급|수급\s*자|수급가구", blob, re.IGNORECASE):
        if "기초생활수급" not in chunks:
            chunks.insert(0, "기초생활수급")
    if "차상위" in blob and "차상위" not in chunks:
        chunks.insert(0, "차상위")

    dom_ordered: list[str] = []
    dom_hit = _life_domain_match(blob)
    if dom_hit:
        for c in dom_hit[1].split():
            s = c.strip()
            if s:
                dom_ordered.append(s)

    seen: set[str] = set()
    ordered: list[str] = []
    for c in dom_ordered + chunks:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    if not ordered:
        return None
    return " ".join(ordered[:6])


def _apply_subsidy_concrete_service_keyword(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """
    SUBSIDY에서 service_keyword가 '지원금' 등 포괄어만 있을 때,
    income_bracket·요약·이전 턴의 구체 단서(기초생활수급 등)로 치환한다.
    """
    if (result.data_source or "").strip().upper() != "SUBSIDY":
        return result
    if not _is_generic_subsidy_service_keyword(result.service_keyword):
        return result

    concrete = _infer_concrete_subsidy_service_keyword(user_input, previous_request, result)
    prev_kw = (previous_request.service_keyword or "").strip() if previous_request else ""
    if not concrete and prev_kw and not _is_generic_subsidy_service_keyword(prev_kw):
        concrete = prev_kw
    if not concrete:
        d = result.model_dump()
        d["service_keyword"] = None
        mf = list(d.get("missing_fields") or [])
        if "service_keyword" not in mf:
            mf.append("service_keyword")
        reg = d.get("region")
        metro = ""
        if isinstance(reg, dict):
            metro = (reg.get("metropolitan") or "").strip()
        elif reg is not None:
            metro = (getattr(reg, "metropolitan", None) or "").strip()
        if not metro and "region.metropolitan" not in mf:
            mf.append("region.metropolitan")
        d["missing_fields"] = list(dict.fromkeys(mf))
        d["follow_up_needed"] = True
        qs: list[str] = []
        qs.append(
            "어떤 분야·상황의 복지·지원을 찾으시는지 구체적으로 알려주시겠어요? "
            "예: 육아·보육, 장애인 급여, 기초생활, 청년, 한부모, 주거 등."
        )
        if not metro:
            qs.append("거주하시는 시·도도 알려주시면 지역 맞춤으로 찾아드립니다. (예: 서울, 경기)")
        d["follow_up_questions"] = qs
        d["raw_input"] = user_input.strip()
        return ParsedUserRequest(**d)

    d = result.model_dump()
    d["service_keyword"] = concrete
    d["raw_input"] = user_input.strip()
    return ParsedUserRequest(**d)


def _apply_complaint_keyword_short_utterance(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """COMPLAINT인데 키워드가 비어 있으면 짧은 발화에서 창업·사업자 등 추론."""
    if (result.data_source or "").strip().upper() != "COMPLAINT":
        return result
    if (result.service_keyword or "").strip():
        return result
    if previous_request is None:
        return result
    kw, need_kw_fu = _infer_complaint_service_keyword(user_input, previous_request)
    if not kw:
        return result
    d = result.model_dump()
    d["service_keyword"] = kw
    mf = [x for x in d.get("missing_fields") or [] if x != "service_keyword"]
    d["missing_fields"] = list(dict.fromkeys(mf))
    if need_kw_fu or "service_keyword" in d["missing_fields"]:
        d["follow_up_needed"] = True
        d["follow_up_questions"] = [
            "어떤 민원이나 서류(예: 사업자등록, 등본, 특정 신고)를 찾으시는지 알려주세요.",
        ]
    else:
        if not d["missing_fields"]:
            d["follow_up_needed"] = False
            d["follow_up_questions"] = []
        else:
            d["follow_up_needed"] = True
            if not d.get("follow_up_questions"):
                d["follow_up_questions"] = []
    d["raw_input"] = user_input.strip()
    return ParsedUserRequest(**d)


# 민원 한 줄 질문에서 "어디서/발급/인터넷" 등 → 신청방법안내에 가깝다고 보는 신호
_COMPLAINT_METHOD_OR_CHANNEL_RE = re.compile(
    r"(발급|발급받|떼|뽑|인터넷|온라인|어디서|방법|어떻게|신청|열람|"
    r"확인서|증명서|대장|등본|초본|수령|출력|다운로드|모바일)",
    re.IGNORECASE,
)


def _apply_complaint_search_ready_normalize(
    user_input: str,
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """
    COMPLAINT에서 data_source·intent·service_keyword가 채워졌으면
    LLM이 과도하게 follow_up_needed=true를 주는 경우를 줄여 Knowledge까지 진행되게 한다.
    (민원 DB는 region 미필수 — 한 턴에 서류·업무가 분명하면 검색 시도)
    """
    if (result.data_source or "").strip().upper() != "COMPLAINT":
        return result
    if (result.selected_service_id or "").strip():
        return result
    mf = list(result.missing_fields or [])
    if "data_source" in mf:
        return result
    if not (
        (result.data_source or "").strip()
        and (result.intent or "").strip()
        and (result.service_keyword or "").strip()
    ):
        return result

    text = (user_input or "").strip()
    d = result.model_dump()
    intent = (d.get("intent") or "").strip()
    if intent == "서비스조회" and _COMPLAINT_METHOD_OR_CHANNEL_RE.search(text):
        d["intent"] = "신청방법안내"

    d["missing_fields"] = []
    d["follow_up_needed"] = False
    d["follow_up_questions"] = []
    if not (d.get("raw_input") or "").strip():
        d["raw_input"] = text
    return ParsedUserRequest(**d)


def _parse_numeric_choice(user_input: str) -> Optional[int]:
    """순수 번호 선택(1-based). 해당 없으면 None."""
    text = (user_input or "").strip()
    if not text:
        return None
    if re.match(r"^(첫\s*번째|첫번째|1번째|일번)$", text):
        return 1
    m = re.match(r"^(\d+)\s*(?:번)?\.?$", text)
    if m:
        return int(m.group(1))
    return None


def _parse_candidate_index_from_utterance(user_input: str) -> Optional[int]:
    """'이제 2번 알려줘', '1번' 등에서 후보 번호(1-based) 추출."""
    text = (user_input or "").strip()
    if not text:
        return None
    plain = _parse_numeric_choice(user_input)
    if plain is not None:
        return plain
    m = re.search(r"(?<!\d)(\d{1,2})\s*번(?:째)?", text)
    if m:
        return int(m.group(1))
    return None


_METRO_SHORT_REPLY_RE = re.compile(
    r"^(서울|부산|대구|인천|광주|대전|울산|세종|경기|강원|충남|충북|전남|전북|경남|경북|제주)",
    re.IGNORECASE,
)

# (정규화된 광역명, 발화에서 찾을 패턴)
_METRO_CANON_PATTERNS: list[tuple[str, str]] = [
    ("서울특별시", r"서울(시|특별시)?"),
    ("부산광역시", r"부산(시|광역시)?"),
    ("대구광역시", r"대구(시|광역시)?"),
    ("인천광역시", r"인천(시|광역시)?"),
    ("광주광역시", r"광주(시|광역시)?"),
    ("대전광역시", r"대전(시|광역시)?"),
    ("울산광역시", r"울산(시|광역시)?"),
    ("세종특별자치시", r"세종"),
    ("경기도", r"경기(도)?"),
    ("강원특별자치도", r"강원"),
    ("충청북도", r"충북|충청북도"),
    ("충청남도", r"충남|충청남도"),
    ("전북특별자치도", r"전북|전라북도"),
    ("전라남도", r"전남|전라남도"),
    ("경상북도", r"경북|경상북도"),
    ("경상남도", r"경남|경상남도"),
    ("제주특별자치도", r"제주"),
]

# (부정 패턴, Case의 metropolitan 문자열에 포함될 토큰)
_REGION_NEGATION_RULES: list[tuple[str, str]] = [
    (r"서울\s*(?:이|가|은|는)?\s*아니|나\s*서울\s*아니|서울\s*안\s*살|서울\s*살지\s*않|서울\s*거주\s*아니", "서울"),
    (r"인천\s*(?:이|가|은|는)?\s*아니|인천\s*안\s*살|나\s*인천\s*아니", "인천"),
    (r"부산\s*(?:이|가|은|는)?\s*아니|부산\s*안\s*살", "부산"),
    (r"대구\s*(?:이|가|은|는)?\s*아니", "대구"),
    (r"광주\s*(?:이|가|은|는)?\s*아니", "광주"),
    (r"대전\s*(?:이|가|은|는)?\s*아니", "대전"),
    (r"울산\s*(?:이|가|은|는)?\s*아니", "울산"),
    (r"세종\s*(?:이|가|은|는)?\s*아니", "세종"),
    (r"경기\s*(?:이|가|은|는)?\s*아니|경기도\s*아니", "경기"),
    (r"강원\s*(?:이|가|은|는)?\s*아니", "강원"),
    (r"제주\s*(?:이|가|은|는)?\s*아니", "제주"),
]

_REGION_UNKNOWN_OR_CLEAR_RE = re.compile(
    r"(?:거주|지역).{0,14}(?:없|모르|몰라|잘\s*모르|아직)|"
    r"지역\s*(?:없|모르|몰라)|시도\s*몰라|어느\s*시도|"
    r"지역\s*(?:비워|초기화|리셋)|광역시\s*없",
    re.IGNORECASE,
)


def _effective_metropolitan(
    result: ParsedUserRequest, previous_request: Optional[ParsedUserRequest]
) -> str:
    for req in (result, previous_request):
        if req is None or req.region is None:
            continue
        m = (req.region.metropolitan or "").strip()
        if m:
            return m
    return ""


def _canon_metro_from_text_fragment(fragment: str) -> Optional[str]:
    t = (fragment or "").strip()
    if not t:
        return None
    for canon, pat in _METRO_CANON_PATTERNS:
        if re.search(pat, t, re.IGNORECASE):
            return canon
    return None


def _apply_region_user_correction(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """
    '서울 아니야' → metropolitan 비우기 + 재질문, '아니고 인천' → 인천으로 갱신.
    짧은 '인천'만 말한 턴은 시·도 설정(LLM이 비운 경우 보완).
    """
    text = (user_input or "").strip()
    if not text:
        return result

    d = result.model_dump()
    ds = (d.get("data_source") or "").strip().upper()
    active_m = _effective_metropolitan(result, previous_request)

    neg_token: Optional[str] = None
    for pat, tok in _REGION_NEGATION_RULES:
        if re.search(pat, text, re.IGNORECASE):
            neg_token = tok
            break

    handled = False

    if neg_token and neg_token in active_m:
        parts = re.split(r"\s*아니(?:야|요|다|에요|고|서)\s*", text, maxsplit=1, flags=re.IGNORECASE)
        tail = parts[-1].strip() if len(parts) > 1 else ""
        new_m = _canon_metro_from_text_fragment(tail) if tail else None
        if not new_m:
            new_m = _canon_metro_from_text_fragment(text)
            if new_m and neg_token in new_m:
                new_m = None
        if new_m:
            d["region"] = {"metropolitan": new_m, "district": None}
            mf = [x for x in (d.get("missing_fields") or []) if x != "region.metropolitan"]
            d["missing_fields"] = mf
            if not mf:
                d["follow_up_needed"] = False
                d["follow_up_questions"] = []
            else:
                d["follow_up_needed"] = True
                if not d.get("follow_up_questions"):
                    d["follow_up_questions"] = []
        else:
            d["region"] = {"metropolitan": None, "district": None}
            mf = [x for x in (d.get("missing_fields") or []) if x != "region.metropolitan"]
            if ds == "SUBSIDY":
                d["missing_fields"] = list(dict.fromkeys([*mf, "region.metropolitan"]))
                d["follow_up_needed"] = True
                d["follow_up_questions"] = [
                    "알겠습니다. 실제 거주하시는 시·도를 알려주시면 이어서 찾아드리겠습니다. (예: 서울, 경기, 인천)",
                ]
            else:
                d["missing_fields"] = mf
                d["follow_up_needed"] = True
                d["follow_up_questions"] = [
                    "알겠습니다. 실제 거주하시는 시·도(또는 시·군·구)를 알려주시면 이어서 찾아드리겠습니다.",
                ]
        handled = True

    elif _REGION_UNKNOWN_OR_CLEAR_RE.search(text) and not _canon_metro_from_text_fragment(text):
        d["region"] = {"metropolitan": None, "district": None}
        mf = [x for x in (d.get("missing_fields") or []) if x != "region.metropolitan"]
        if ds == "SUBSIDY":
            d["missing_fields"] = list(dict.fromkeys([*mf, "region.metropolitan"]))
            d["follow_up_needed"] = True
            d["follow_up_questions"] = [
                "거주하시는 시·도를 알려주시면 이어서 찾아드리겠습니다. (예: 서울, 경기, 인천)",
            ]
        else:
            d["missing_fields"] = mf
            d["follow_up_needed"] = True
            d["follow_up_questions"] = [
                "거주하시는 시·도(또는 시·군·구)를 알려주시면 안내를 맞추겠습니다.",
            ]
        handled = True

    if not handled and _METRO_SHORT_REPLY_RE.match(text) and len(text) <= 16:
        cm = _canon_metro_from_text_fragment(text)
        cur = None
        if isinstance(d.get("region"), dict):
            cur = (d["region"].get("metropolitan") or "").strip()
        if cm and (not cur or cm != cur):
            d["region"] = {"metropolitan": cm, "district": None}
            mf = [x for x in (d.get("missing_fields") or []) if x != "region.metropolitan"]
            d["missing_fields"] = mf
            if not mf:
                d["follow_up_needed"] = False
                d["follow_up_questions"] = []
            handled = True

    if not handled:
        return result
    d["raw_input"] = user_input.strip()
    return ParsedUserRequest(**d)


def _apply_short_reply_merge_previous_case(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """짧은 답에서 모델이 region·profile을 비운 경우 직전 케이스에서 복원(지역만 말한 턴은 제외)."""
    if previous_request is None:
        return result
    text = (user_input or "").strip()
    if len(text) > 48:
        return result
    if _METRO_SHORT_REPLY_RE.match(text) and len(text) <= 16:
        return result

    d = result.model_dump()
    changed = False

    pr_m = None
    if previous_request.region is not None:
        pr_m = (previous_request.region.metropolitan or "").strip()
    cr = d.get("region")
    cur_m = None
    if isinstance(cr, dict):
        cur_m = (cr.get("metropolitan") or "").strip()
    if pr_m and not cur_m:
        if cr is None or not isinstance(cr, dict):
            d["region"] = previous_request.region.model_dump()
        else:
            nd = dict(cr)
            nd["metropolitan"] = previous_request.region.metropolitan
            if not nd.get("district") and previous_request.region.district:
                nd["district"] = previous_request.region.district
            d["region"] = nd
        changed = True

    pup = previous_request.user_profile
    cup = d.get("user_profile")
    if pup is not None:
        p_d = pup.model_dump()
        if cup is None or not isinstance(cup, dict):
            if any(p_d.get(k) for k in ("age", "income_bracket", "family_status")) or p_d.get(
                "special_conditions"
            ):
                d["user_profile"] = dict(p_d)
                changed = True
        else:
            merged = dict(cup)
            sub = False
            if merged.get("income_bracket") is None and p_d.get("income_bracket"):
                merged["income_bracket"] = p_d["income_bracket"]
                sub = True
            if merged.get("family_status") is None and p_d.get("family_status"):
                merged["family_status"] = p_d["family_status"]
                sub = True
            if merged.get("age") is None and p_d.get("age") is not None:
                merged["age"] = p_d["age"]
                sub = True
            sc = list(merged.get("special_conditions") or [])
            for x in p_d.get("special_conditions") or []:
                if x and x not in sc:
                    sc.append(x)
                    sub = True
            if sub:
                merged["special_conditions"] = sc
                d["user_profile"] = merged
                changed = True

    if (
        previous_request.subsidy_persona is not None
        and (previous_request.data_source or "").strip().upper() == "SUBSIDY"
        and (d.get("data_source") or "").strip().upper() != "COMPLAINT"
    ):
        d_sp = d.get("subsidy_persona")
        empty_sp = d_sp is None or (
            isinstance(d_sp, dict)
            and d_sp.get("registered_disability") is None
            and d_sp.get("multicultural_family") is None
        )
        if empty_sp:
            d["subsidy_persona"] = previous_request.subsidy_persona.model_dump()
            changed = True

    if not changed:
        return result
    d["raw_input"] = user_input.strip()
    return ParsedUserRequest(**d)


_VOLUNTEER_COMPLAINT_AFTER_SUBSIDY_RE = re.compile(
    r"민원\s*(하고|할래|할게|하자|해|필요|이\s*필요)|하고\s*싶.*민원|민원\s*쪽|서류\s*처리",
    re.IGNORECASE,
)


def _apply_volunteer_complaint_after_subsidy(
    user_input: str,
    previous_request: Optional[ParsedUserRequest],
    result: ParsedUserRequest,
) -> ParsedUserRequest:
    """지원(SUBSIDY) 대화 뒤 '민원 하고 싶어'처럼 행정 쪽만 분명할 때 COMPLAINT로 확정."""
    if previous_request is None:
        return result
    prev_ds = (previous_request.data_source or "").strip().upper()
    if prev_ds != "SUBSIDY":
        return result
    text = (user_input or "").strip()
    if not _VOLUNTEER_COMPLAINT_AFTER_SUBSIDY_RE.search(text):
        return result
    if _explicit_subsidy_axis(text):
        return result

    cur_ds = (result.data_source or "").strip().upper()
    if cur_ds not in ("", "COMPLAINT"):
        return result
    d = result.model_dump()
    if cur_ds != "COMPLAINT":
        d["data_source"] = "COMPLAINT"
        if not d.get("intent") or d.get("intent") == "기타":
            d["intent"] = "서비스조회"
        mf = [x for x in (d.get("missing_fields") or []) if x != "data_source"]
        d["missing_fields"] = mf
        d["follow_up_needed"] = bool(mf)
        if not mf:
            d["follow_up_questions"] = []

    if previous_request.region is not None:
        if d.get("region") is None:
            d["region"] = previous_request.region.model_dump()
        elif isinstance(d.get("region"), dict):
            pr = previous_request.region.model_dump()
            cr = dict(d["region"])
            if not (cr.get("metropolitan") or "").strip() and pr.get("metropolitan"):
                cr["metropolitan"] = pr["metropolitan"]
            if not (cr.get("district") or "").strip() and pr.get("district"):
                cr["district"] = pr["district"]
            d["region"] = cr
    if d.get("user_profile") is None and previous_request.user_profile is not None:
        d["user_profile"] = previous_request.user_profile.model_dump()

    d["selected_service_id"] = None
    d["raw_input"] = user_input.strip()
    return ParsedUserRequest(**d)


def _apply_presented_order_selection(
    user_input: str,
    presented_service_ids: list[str],
    last_multicandidate_service_ids: list[str],
    result: ParsedUserRequest,
    previous_request: Optional[ParsedUserRequest] = None,
) -> ParsedUserRequest:
    """직전에 제시된 후보 번호로 selected_service_id 확정(상세 1건 본 뒤에도 이전 다후보 목록 사용)."""
    idx = _parse_candidate_index_from_utterance(user_input)
    if idx is None:
        return result

    ids: list[str] = []
    if len(presented_service_ids) >= 2:
        ids = list(presented_service_ids)
    elif len(last_multicandidate_service_ids) >= 2:
        ids = list(last_multicandidate_service_ids)
    else:
        ids = list(presented_service_ids)

    if not ids or idx < 1 or idx > len(ids):
        return result
    sid = ids[idx - 1]
    d = result.model_dump()
    d["selected_service_id"] = sid
    inferred_ds = infer_data_source_from_service_id(sid)
    prev_ds = ((previous_request.data_source or "").strip() if previous_request else "")
    if inferred_ds:
        d["data_source"] = inferred_ds
    elif prev_ds.upper() in ("COMPLAINT", "SUBSIDY"):
        d["data_source"] = prev_ds
    d["follow_up_needed"] = False
    d["follow_up_questions"] = []
    mf = [x for x in (d.get("missing_fields") or []) if x != "selected_service_id"]
    d["missing_fields"] = mf
    d["raw_input"] = user_input.strip()
    if previous_request:
        if not d.get("service_keyword") and previous_request.service_keyword:
            d["service_keyword"] = previous_request.service_keyword
        d_sp = d.get("subsidy_persona")
        empty_sp = d_sp is None or (
            isinstance(d_sp, dict)
            and d_sp.get("registered_disability") is None
            and d_sp.get("multicultural_family") is None
        )
        if empty_sp and previous_request.subsidy_persona is not None:
            d["subsidy_persona"] = previous_request.subsidy_persona.model_dump()
        if previous_request.region is not None:
            if d.get("region") is None:
                d["region"] = previous_request.region.model_dump()
            elif isinstance(d.get("region"), dict):
                pr = previous_request.region.model_dump()
                cr = dict(d["region"])
                if not cr.get("metropolitan") and pr.get("metropolitan"):
                    cr["metropolitan"] = pr["metropolitan"]
                if not cr.get("district") and pr.get("district"):
                    cr["district"] = pr["district"]
                d["region"] = cr
        if d.get("user_profile") is None and previous_request.user_profile is not None:
            d["user_profile"] = previous_request.user_profile.model_dump()
        if not d.get("data_source") and previous_request.data_source:
            d["data_source"] = previous_request.data_source
        if not d.get("intent") and previous_request.intent:
            d["intent"] = previous_request.intent
    return ParsedUserRequest(**d)


def _supervisor_fn(inputs: dict) -> ParsedUserRequest:
    user_input: str = inputs["user_input"]
    previous_request: Optional[ParsedUserRequest] = inputs.get("previous_request")
    previous_evidence_pack: Optional[EvidencePack] = inputs.get("previous_evidence_pack")
    presented_service_ids: list[str] = list(inputs.get("presented_service_ids") or [])
    last_multicandidate_service_ids: list[str] = list(
        inputs.get("last_multicandidate_service_ids") or []
    )

    model = _build_model()
    parser = _build_parser()
    prompt = _build_prompt(parser)

    prev_str = previous_request.to_json_str() if previous_request else "없음"
    prev_services_str = _format_previous_services(previous_evidence_pack)

    chain = prompt | model | parser

    result: ParsedUserRequest = chain.invoke(
        {
            "user_input": user_input,
            "previous_case": prev_str,
            "previous_services": prev_services_str,
        },
    )
    result = _apply_subsidy_region_followup_merge(
        user_input, previous_request, presented_service_ids, result
    )
    result = _apply_data_source_clarification_reply(
        user_input, previous_request, presented_service_ids, result
    )
    result = _apply_volunteer_complaint_after_subsidy(user_input, previous_request, result)
    result = _apply_disability_negation_clear_selection(
        user_input,
        previous_request,
        previous_evidence_pack,
        presented_service_ids,
        result,
    )
    result = _apply_birth_dual_path_reset(user_input, result)
    result = _apply_topic_shift_reset(user_input, previous_request, result)
    result = _apply_cross_axis_switch_carry(
        user_input, previous_request, presented_service_ids, result
    )
    # '다른 거 할게' 직전에만 짧은 답 병합 → other_topic에서 프로필 초기화가 덮어쓰이지 않게
    result = _apply_short_reply_merge_previous_case(user_input, previous_request, result)
    result = _apply_subsidy_persona_short_reply(user_input, previous_request, result)
    result = _apply_other_topic_colloquial_service_keyword_first(
        user_input, previous_request, presented_service_ids, result
    )
    result = _apply_complaint_keyword_short_utterance(user_input, previous_request, result)
    result = _apply_life_domain_service_keyword_resolution(user_input, previous_request, result)
    result = _apply_subsidy_concrete_service_keyword(user_input, previous_request, result)
    result = _apply_complaint_search_ready_normalize(user_input, result)
    result = _apply_region_user_correction(user_input, previous_request, result)
    result = _ensure_subsidy_persona_followup(
        result,
        user_input=user_input,
        presented_service_ids=presented_service_ids,
    )
    return _apply_presented_order_selection(
        user_input,
        presented_service_ids,
        last_multicandidate_service_ids,
        result,
        previous_request,
    )


supervisor_chain = RunnableLambda(_supervisor_fn)

