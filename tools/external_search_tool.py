"""
Action Agent 전용 외부 검색 툴.

Brave Search API로 공공 사이트 정보를 보완 검색한다.
필드와 무관한 스니펫 가중(정적 terms/must)은 쓰지 않고, Brave 원순서·LLM 발췌로 필드 정합만 맞춘다.

Brave q = 서비스 표시명에서 뽑은 핵심어만.
필드별 정적 키워드(terms/must 등)는 사용하지 않음 — 잘못된 스니펫 가중을 줄이기 위함.
FIELD_LABEL_KO: 스키마 field_name → 한글 라벨만 (발췌 LLM·프롬프트용). 미등록 필드는 LLM으로 짧은 라벨 생성(옵션).
EXTERNAL_SEARCH_USE_LLM_EXTRACT=1(기본): 검색 스니펫 후보 중 **해당 필드에 맞는 내용만** LLM이 발췌.
EXTERNAL_SEARCH_USE_LLM_FIELD_LABEL=1(기본): FIELD_LABEL_KO에 없는 field_name일 때 한글 라벨만 LLM 생성.
한글 비율 필터: 제목+요약 스니펫에서 한글 음절 비율이 DEFAULT_MIN_HANGUL_RATIO 미만이면 제외(환경변수 미사용).
  ※ Brave가 주는 스니펫만으로 판단하며, 본문 HTML을 가져오지는 않음.
원본 출처는 Brave가 준 http(s) URL만 사용하며, URL을 확정하지 못하면 value를 반환하지 않는다.
"""

from __future__ import annotations

import json
import logging
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# .env를 안 써도 적용되는 내부 기본 한글 비율 제한(제목+요약 기준)
DEFAULT_MIN_HANGUL_RATIO = 0.5

# 스키마 field_name → 한글 라벨 (발췌 LLM·로그용). 검색어·가중 키워드 아님.
FIELD_LABEL_KO: Dict[str, str] = {
    "service_name": "서비스명",
    "category": "서비스유형",
    "required_documents": "구비서류",
    "application_channel": "신청채널",
    "managing_agency_name": "관리기관",
    "department_name": "소관부서",
    "contact": "문의처",
    "legal_basis": "법적근거",
    "guide_page_url": "안내페이지",
    "issuance_output": "발급물",
    "fee": "수수료",
    "fee_detail": "수수료세부",
    "processing": "처리절차",
    "retention_period": "보관기간",
    "service_purpose": "서비스목적",
    "service_summary": "서비스요약",
    "service_content": "서비스내용",
    "eligibility_requirements": "자격요건",
    "selection_criteria": "선정기준",
    "application_period": "신청시기",
    "how_to_apply": "신청방법",
    "receiving_agency": "접수기관",
    "duplicate_benefit_allowed": "중복수혜",
    "incompatible_services": "중복불가서비스",
    "online_issuance_available": "온라인발급",
    "external_site_url": "상세URL",
    "service_id": "서비스ID",
    "name": "서비스명",
    "event_type": "사건유형",
    "target_desc": "대상설명",
    "due_date": "기한",
    "docs_required": "구비서류",
    "channel": "신청채널",
    "exceptions": "예외사항",
    "precedence": "우선순위",
    "support_target": "지원대상·수급요건",
}


def _env_bool(name: str, default: bool = True) -> bool:
    v = (os.environ.get(name) or "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "yes", "on")


def _valid_http_url(url: Any) -> bool:
    if not url or not isinstance(url, str):
        return False
    u = url.strip()
    return u.startswith("http://") or u.startswith("https://")


def _count_hangul_syllables(s: str) -> int:
    """가~힣 (현대 한글 음절)."""
    return sum(1 for c in s if "\uac00" <= c <= "\ud7a3")


def _hangul_ratio_in_snippet(title: str, description: str) -> float:
    blob = f"{title or ''} {description or ''}"
    compact = "".join(blob.split())
    if not compact:
        return 0.0
    h = _count_hangul_syllables(compact)
    return h / len(compact)


def _min_hangul_ratio_from_env() -> Optional[float]:
    """
    한글 비율 제한은 툴 내부에서 고정 적용한다.
    (환경변수 EXTERNAL_SEARCH_MIN_HANGUL_RATIO는 사용하지 않음)
    """
    return DEFAULT_MIN_HANGUL_RATIO


def _filter_brave_items_hangul_ratio(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    min_r = _min_hangul_ratio_from_env()
    if min_r is None:
        return items
    out: List[Dict[str, Any]] = []
    for it in items:
        t = str(it.get("title") or "")
        d = str(it.get("description") or "")
        if _hangul_ratio_in_snippet(t, d) >= min_r:
            out.append(it)
    return out


def _llm_field_label_for_unknown(
    field_name: str,
    service_name: str,
    query_context: str,
) -> Optional[str]:
    """FIELD_LABEL_KO에 없는 field_name용 한글 라벨 한 줄 (발췌 프롬프트용)."""
    key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key or key.startswith("your-"):
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None

    client = OpenAI(api_key=key)
    sys_msg = (
        "너는 공공 서비스 데이터 스키마를 설명하는 도우미다. "
        "영문 필드명이 무엇을 뜻하는지 한국어로 짧게만 적는다. JSON 한 객체만."
    )
    user_msg = (
        f"field_name={field_name}\n"
        f"service_name={service_name[:300]}\n"
        f"context={query_context[:600]}\n"
        '출력: {"label_ko": "2~12자 한글"}'
    )
    try:
        resp = client.chat.completions.create(
            model=os.getenv("EXTERNAL_SEARCH_LLM_MODEL", "gpt-4o-mini"),
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return None
        lab = str(obj.get("label_ko") or "").strip()
        return lab if lab else None
    except Exception as e:
        logger.warning("LLM field label failed: %s", e)
        return None


def resolve_field_label(field_name: str, service_name: str, query_context: str) -> str:
    """필드 표시용 한글 라벨. 정적 매핑 우선, 없으면 LLM 또는 field_name 그대로."""
    if field_name in FIELD_LABEL_KO:
        return FIELD_LABEL_KO[field_name]
    if not _env_bool("EXTERNAL_SEARCH_USE_LLM_FIELD_LABEL", True):
        return field_name
    ll = _llm_field_label_for_unknown(field_name, service_name, query_context)
    return ll if ll else field_name


def _llm_extract_value_from_search_results(
    field_name: str,
    field_label: str,
    service_name: str,
    query_context: str,
    candidates: List[Dict[str, str]],
) -> Optional[Tuple[str, str]]:
    """Brave 스니펫 후보들 중에서 해당 필드에 맞는 내용만 발췌. 반환: (value, source_url) 또는 None."""
    if not candidates:
        return None
    key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not key or key.startswith("your-"):
        return None
    try:
        from openai import OpenAI
    except ImportError:
        return None

    lines: List[str] = []
    for i, c in enumerate(candidates):
        u = c.get("url") or ""
        t = (c.get("title") or "").strip()
        d = (c.get("description") or "").strip()
        lines.append(f"[{i}] URL: {u}\n제목: {t}\n요약: {d}")
    block = "\n\n".join(lines)

    sys_msg = (
        "너는 한국 공공 민원·복지 안내를 검수하는 도우미다.\n"
        "웹 검색 스니펫만으로 **지정된 스키마 필드**에 해당하는 정보만 골라 짧게 정리한다.\n"
        "규칙:\n"
        f"- 목표 필드: {field_label} (field_name={field_name})\n"
        "- 예: 신청방법(how_to_apply)이면 온라인/방문/복지로/민원24 등 **접수 방법·경로**만. "
        "신청기간·접수기간만 나오고 신청 방법이 없으면 chosen_index=null.\n"
        "- 예: 신청기간(application_period)이면 **일정·기간**만. 자격요건·구비서류만 있으면 null.\n"
        "- 스니펫에 없는 내용은 상상하지 말 것. 발췌·요약만 허용.\n"
        "- 반드시 JSON 한 객체만 출력."
    )
    user_msg = (
        f"서비스(참고): {service_name}\n"
        f"추가 맥락: {query_context[:800]}\n\n"
        f"{block}\n\n"
        '출력: {"chosen_index": 정수 또는 null, "value": "한국어 문장 또는 null", '
        '"source_url": "선택한 항목의 URL과 동일하게"}\n'
        "적합한 스니펫이 없으면 chosen_index=null, value=null, source_url=null."
    )
    try:
        client = OpenAI(api_key=key)
        resp = client.chat.completions.create(
            model=os.getenv("EXTERNAL_SEARCH_LLM_MODEL", "gpt-4o-mini"),
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
        )
        raw = (resp.choices[0].message.content or "").strip()
        obj = json.loads(raw)
        if not isinstance(obj, dict):
            return None
        idx_raw = obj.get("chosen_index")
        val = obj.get("value")
        url_out = obj.get("source_url")
        if idx_raw is None or val is None or not str(val).strip():
            return None
        try:
            idx = int(idx_raw)
        except (TypeError, ValueError):
            return None
        if idx < 0 or idx >= len(candidates):
            return None
        canon = str(candidates[idx].get("url") or "").strip()
        if url_out and str(url_out).strip() != canon:
            url_out = canon
        if not _valid_http_url(canon):
            return None
        return (str(val).strip(), canon)
    except Exception as e:
        logger.warning("LLM extract from search results failed: %s", e)
        return None


def _service_name_core_keywords(service_name: str, *, max_tokens: int = 6) -> str:
    """Brave 검색 q용: 서비스 표시명에서만 핵심 토큰을 뽑는다."""
    s = " ".join(str(service_name or "").split()).strip()
    if not s:
        return ""
    if re.fullmatch(r"(?i)(SUBSIDY|COMPLAINT)_\d+", s):
        return ""
    s = re.sub(r"\([^)]{0,200}\)", " ", s)
    s = re.sub(r"\[[^\]]{0,200}\]", " ", s)
    s = re.sub(r"[·•|/]", " ", s)
    stop = {
        "및",
        "등",
        "관련",
        "기타",
        "민원",
        "서비스",
        "사업",
        "안내",
    }
    parts: List[str] = []
    for w in s.split():
        w = w.strip()
        if len(w) < 2:
            continue
        if w in stop:
            continue
        parts.append(w)
        if len(parts) >= max_tokens:
            break
    if parts:
        return " ".join(parts)
    compact = re.sub(r"\s+", "", s)
    return (s[:80] or "").strip() if len(compact) >= 2 else ""


def _build_brave_query_from_service_name(service_name: str) -> str:
    svc = str(service_name).strip()
    core = _service_name_core_keywords(svc)
    return (core if core else svc).strip()


def _split_chunks(text: str) -> List[str]:
    if not text or not text.strip():
        return []
    t = text.replace("\n", " ")
    raw = re.split(r"[·\.]\s*|\.\s+", t)
    chunks = [x.strip() for x in raw if x.strip() and len(x.strip()) >= 4]
    if len(chunks) <= 1:
        chunks = [t.strip()]
    return chunks


def _first_snippet_from_brave_results(
    ranked_items: List[Dict[str, Any]],
    scan_limit: int,
) -> Tuple[Optional[str], Optional[str], str]:
    combined_raw_parts: List[str] = []
    for item in ranked_items[:scan_limit]:
        title = str(item.get("title") or "").strip()
        desc = str(item.get("description") or "").strip()
        url = item.get("url")
        combined = f"{title} {desc}".strip()
        if title and desc:
            combined_raw_parts.append(f"{title}\n{desc}")
        elif combined:
            combined_raw_parts.append(combined)
        if combined and _valid_http_url(url):
            raw_blob = "\n\n".join(combined_raw_parts)
            return combined[:4000], str(url).strip(), raw_blob
    return None, None, "\n\n".join(combined_raw_parts) if combined_raw_parts else ""


def _normalize_brave_api_key(raw: str | None) -> str | None:
    if not raw:
        return None
    s = raw.strip()
    if "token=" in s:
        s = s.split("token=", 1)[1]
    s = s.strip().strip("\"' ")
    return s or None


def _load_project_dotenv_if_brave_key_missing() -> None:
    if _normalize_brave_api_key(os.getenv("BRAVE_API_KEY")):
        return
    try:
        from pathlib import Path

        from dotenv import load_dotenv

        root = Path(__file__).resolve().parent.parent
        load_dotenv(root / ".env", override=False)
    except Exception:
        pass


def search_public_service_site(
    service_name: str,
    field_name: str,
    query_context: str,
) -> Dict[str, Optional[str]]:
    """특정 서비스의 누락 필드를 보완하기 위해 외부(Brave Web Search)를 검색한다."""
    if os.getenv("EXTERNAL_SEARCH_TOOL_DRY_RUN", "").strip() == "1":
        return {
            "field_name": field_name,
            "value": None,
            "source_url": None,
            "raw_snippet": "DRY_RUN=1 (Brave API 호출 생략)",
        }

    _load_project_dotenv_if_brave_key_missing()
    brave_api_key = _normalize_brave_api_key(os.getenv("BRAVE_API_KEY"))
    if not brave_api_key or brave_api_key.startswith("your-"):
        return {
            "field_name": field_name,
            "value": None,
            "source_url": None,
            "raw_snippet": "Missing or placeholder BRAVE_API_KEY",
        }

    field_label = resolve_field_label(field_name, service_name, query_context)

    q = _build_brave_query_from_service_name(service_name)
    if not q:
        return {
            "field_name": field_name,
            "value": None,
            "source_url": None,
            "raw_snippet": "Empty query",
        }

    params: Dict[str, Any] = {
        "q": q,
        "count": int(os.getenv("EXTERNAL_SEARCH_TOOL_NUM_RESULTS", "8")),
        "country": os.getenv("EXTERNAL_SEARCH_TOOL_COUNTRY", "KR"),
        "search_lang": os.getenv("EXTERNAL_SEARCH_TOOL_LANG", "ko"),
    }

    url = "https://api.search.brave.com/res/v1/web/search?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(
        url=url,
        headers={
            "Accept": "application/json",
            "X-Subscription-Token": brave_api_key,
        },
        method="GET",
    )
    try:
        with urllib.request.urlopen(
            request, timeout=float(os.getenv("EXTERNAL_SEARCH_TOOL_TIMEOUT_SEC", "10"))
        ) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        status = getattr(e, "code", None)
        body_text: str | None = None
        if isinstance(e, urllib.error.HTTPError):
            try:
                body_bytes = e.read()
                body_text = body_bytes.decode("utf-8", errors="replace") if body_bytes else None
            except Exception:
                body_text = None

        detail = f"Request failed: {type(e).__name__}"
        if status is not None:
            detail += f" (status={status})"
        detail += f": {e}"
        if body_text:
            detail += f"\nresponse_body: {body_text}"

        return {
            "field_name": field_name,
            "value": None,
            "source_url": None,
            "raw_snippet": detail,
        }

    web = payload.get("web") or {}
    items_raw = web.get("results") or []
    if not items_raw:
        message = payload.get("error", {}).get("message") or "No items"
        return {
            "field_name": field_name,
            "value": None,
            "source_url": None,
            "raw_snippet": f"No results: {message}",
        }

    items = [it for it in items_raw if _valid_http_url(it.get("url"))]
    if not items:
        return {
            "field_name": field_name,
            "value": None,
            "source_url": None,
            "raw_snippet": "Brave 결과에 유효한 원본 URL(http/https)이 없습니다.",
        }

    items = _filter_brave_items_hangul_ratio(items)
    if not items:
        mr = _min_hangul_ratio_from_env()
        return {
            "field_name": field_name,
            "value": None,
            "source_url": None,
            "raw_snippet": (
                f"제목·요약 스니펫의 한글 비율이 {mr:.0%} 미만인 결과만 제외했으나 후보가 없습니다. "
                "EXTERNAL_SEARCH_MIN_HANGUL_RATIO 를 낮추거나 비우면 이 조건을 끌 수 있습니다."
            ),
        }

    ranked = list(items)
    scan_limit = int(os.getenv("EXTERNAL_SEARCH_TOOL_SNIPPET_SCAN", "6"))

    picked_value: Optional[str] = None
    value_source_url: Optional[str] = None

    if _env_bool("EXTERNAL_SEARCH_USE_LLM_EXTRACT", True):
        cand_payload: List[Dict[str, str]] = []
        for it in ranked[:scan_limit]:
            u = it.get("url")
            if not _valid_http_url(u):
                continue
            cand_payload.append(
                {
                    "url": str(u).strip(),
                    "title": str(it.get("title") or ""),
                    "description": str(it.get("description") or ""),
                }
            )
        ext = _llm_extract_value_from_search_results(
            field_name,
            field_label,
            service_name,
            query_context,
            cand_payload,
        )
        if ext:
            picked_value, value_source_url = ext

    if not picked_value:
        picked_value, value_source_url, _ = _first_snippet_from_brave_results(ranked, scan_limit)

    top = (ranked[0] if ranked else items[0]) or {}
    link_top = top.get("url")
    snippet = top.get("description")
    title = top.get("title")

    if not picked_value:
        chunks = _split_chunks(f"{title or ''} {snippet or ''}".strip())
        if chunks:
            picked_value = chunks[0]
        else:
            picked_value = (snippet or title or "").strip() or None

    source_url = value_source_url or (str(link_top) if link_top and _valid_http_url(link_top) else None)

    if picked_value and not source_url:
        for it in ranked:
            u = it.get("url")
            if _valid_http_url(u):
                source_url = str(u).strip()
                break

    if picked_value and not source_url:
        return {
            "field_name": field_name,
            "value": None,
            "source_url": None,
            "raw_snippet": "스니펫은 있으나 원본 URL을 확정하지 못했습니다.",
        }

    raw_snippet: Optional[str] = snippet
    if title and snippet:
        raw_snippet = f"{title}\n{snippet}"
    elif snippet:
        raw_snippet = snippet
    elif title:
        raw_snippet = title
    if source_url and raw_snippet:
        raw_snippet = f"{raw_snippet}\n출처: {source_url}"

    return {
        "field_name": field_name,
        "value": picked_value,
        "source_url": source_url,
        "raw_snippet": raw_snippet,
    }
