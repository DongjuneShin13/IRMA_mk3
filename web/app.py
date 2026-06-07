"""
IRMA 멀티에이전트 웹 서버.

이 PC에서만 실행 (권장, 외부에서 접속 불가):
  cd IRMA_mk3/IRMA_mk2
  pip install -r requirements.txt
  # 또는: python3 -m web

  브라우저: http://127.0.0.1:8080

  GitHub 최신 반영(로컬): 저장소 루트에서 필요 시 scripts/write_code_version.py 실행
  git pull 후 새로고침 — 푸터는 (1) develop 조상 커밋 시각·해시 (2) irma-web HEAD 시각·해시 를 표시.
  develop 줄: IRMA_DEVELOP_BASE_AT → 빌드 시 기록한 develop_base.txt(Git %ci·%h) → 런타임 merge-base.
  develop_base.txt 는 scripts/write_code_version.py 가 배포 빌드에서 생성(Git 커밋 타임스탬프).
  irma-web 줄: IRMA_IRMAWEB_AT → IRMA_CODE_UPDATED_AT → Git HEAD → code_version.txt 순.

수동으로 uvicorn만 쓸 때도 로컬 전용:
  uvicorn web.app:app --host 127.0.0.1 --port 8080

Redis 세션 (선택):
  export REDIS_URL=redis://localhost:6379/0

CORS (선택, 쉼표 구분):
  export IRMA_CORS_ORIGINS=http://localhost:3000,https://yourdomain.go.kr
"""

from __future__ import annotations

import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, List, Optional

from dotenv import load_dotenv
from fastapi import Cookie, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(_PROJECT_ROOT / ".env")

os.environ.setdefault("IRMA_QUIET_INNER", "1")


def _absolute_base_url(request: Request) -> str:
    """OG/트위터 카드용 절대 URL. Render 등 프록시 뒤에서는 IRMA_PUBLIC_BASE_URL 권장."""
    env = (os.getenv("IRMA_PUBLIC_BASE_URL") or "").strip().rstrip("/")
    if env:
        return env
    return str(request.base_url).rstrip("/")


def _git_ci_h_label_for_rev(rev: str) -> str:
    """주어진 리비전의 커밋터 시각(%ci) + 짧은 해시."""
    try:
        r = subprocess.run(
            ["git", "-C", str(_PROJECT_ROOT), "log", "-1", "--format=%ci\t%h", rev],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if r.returncode != 0:
            return ""
        raw = (r.stdout or "").strip()
        if not raw or "\t" not in raw:
            return ""
        ci, short = raw.split("\t", 1)
        ci, short = ci.strip(), short.strip()
        if not ci:
            return ""
        return f"{ci} · {short}" if short else ci
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return ""


def _git_head_version_label() -> str:
    """현재 HEAD 커밋 시각 + 짧은 해시."""
    return _git_ci_h_label_for_rev("HEAD")


def _develop_base_version_label() -> str:
    """develop 통합 기준 커밋의 Git 커밋 타임스탬프(%ci)·해시."""
    v = (os.getenv("IRMA_DEVELOP_BASE_AT") or "").strip()
    if v:
        return v[:200]
    baked = _PROJECT_ROOT / "develop_base.txt"
    if baked.is_file():
        try:
            line = baked.read_text(encoding="utf-8").strip().splitlines()[0].strip()
            if line:
                return line[:200]
        except OSError:
            pass
    try:
        ok = subprocess.run(
            ["git", "-C", str(_PROJECT_ROOT), "rev-parse", "--verify", "origin/develop^{commit}"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if ok.returncode != 0:
            return ""
        mb = subprocess.run(
            ["git", "-C", str(_PROJECT_ROOT), "merge-base", "HEAD", "origin/develop"],
            capture_output=True,
            text=True,
            timeout=3,
        )
        if mb.returncode != 0:
            return ""
        h = (mb.stdout or "").strip()
        if not h:
            return ""
        return _git_ci_h_label_for_rev(h)[:200]
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return ""


def _irma_web_head_version_label() -> str:
    """irma-web(배포 브랜치) 최신 커밋 시각·해시. Git에 저장된 타임스탬프."""
    v = (os.getenv("IRMA_IRMAWEB_AT") or "").strip()
    if v:
        return v[:200]
    legacy = (os.getenv("IRMA_CODE_UPDATED_AT") or "").strip()
    if legacy:
        return legacy[:200]
    git_label = _git_head_version_label()
    if git_label:
        return git_label[:200]
    p = _PROJECT_ROOT / "code_version.txt"
    if p.is_file():
        try:
            line = p.read_text(encoding="utf-8").strip().splitlines()[0].strip()
            if line:
                return line[:200]
        except OSError:
            pass
    return ""


from infra.manager import run_turn
from infra.redis_state_store import RedisCaseStateStore
from infra.state_store import GLOBAL_STATE_STORE

SESSION_COOKIE = "irma_session_id"
_turn_index_memory: dict[str, int] = {}
_redis_store: Optional[RedisCaseStateStore] = None


def _get_state_store() -> Any:
    global _redis_store
    if os.getenv("REDIS_URL", "").strip():
        if _redis_store is None:
            _redis_store = RedisCaseStateStore()
        return _redis_store
    return GLOBAL_STATE_STORE


def _next_turn_index(session_id: str) -> int:
    store = _get_state_store()
    if isinstance(store, RedisCaseStateStore):
        return store.next_turn_index(session_id)
    _turn_index_memory[session_id] = _turn_index_memory.get(session_id, 0) + 1
    return _turn_index_memory[session_id]


def _reset_turn_index(session_id: str) -> None:
    store = _get_state_store()
    if isinstance(store, RedisCaseStateStore):
        store.reset_turn_index(session_id)
        return
    _turn_index_memory.pop(session_id, None)


app = FastAPI(
    title="IRMA 통합 행정·복지 안내",
    description="민원·지원 정보 통합 안내 API",
    version="1.0.0",
)

_origins = [o.strip() for o in (os.getenv("IRMA_CORS_ORIGINS") or "").split(",") if o.strip()]
if _origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

_templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
_static_dir = Path(__file__).parent / "static"


class ChatRequestBody(BaseModel):
    message: str = Field(..., min_length=1, max_length=8000)


class SelectionOption(BaseModel):
    """다후보 목록 턴: 버튼으로 보낼 1-based 번호와 표시 라벨."""

    index: int = Field(..., ge=1, le=99)
    label: str = Field(..., min_length=1, max_length=500)


class ChatResponseBody(BaseModel):
    reply: str
    session_id: str
    turn_index: int
    selection_options: Optional[List[SelectionOption]] = None


def _selection_options_after_turn(store: Any, session_id: str) -> Optional[List[SelectionOption]]:
    """직전 run_turn 직후 케이스에 제시된 service_id가 2개 이상이면 선택 UI용 옵션 생성."""
    cid = store.get_active_case_id(session_id)
    if not cid:
        return None
    st = store.get_case(cid)
    if st is None:
        return None
    ids = list(st.presented_service_ids or [])
    if len(ids) < 2:
        return None
    labels: list[str] = []
    meta = st.final_answer_meta
    if meta is not None and meta.ordered_services:
        os_list = [str(s).strip() for s in meta.ordered_services if s and str(s).strip()]
        if len(os_list) == len(ids):
            labels = os_list
    if len(labels) != len(ids) and st.evidence_pack and st.evidence_pack.items:
        id_to_name = {
            it.service.service_id: (" ".join(((it.service.name or "").strip()).split()) or "(이름 없음)")
            for it in st.evidence_pack.items
            if it.service and it.service.service_id
        }
        labels = [id_to_name.get(sid, f"후보 {i + 1}") for i, sid in enumerate(ids)]
    elif len(labels) != len(ids):
        labels = [f"후보 {i + 1}" for i in range(len(ids))]
    return [SelectionOption(index=i + 1, label=labels[i]) for i in range(len(ids))]


@app.get("/health")
def health() -> dict[str, Any]:
    redis_ok: Optional[bool] = None
    if os.getenv("REDIS_URL", "").strip():
        try:
            rs = _get_state_store()
            if isinstance(rs, RedisCaseStateStore):
                rs._r.ping()
                redis_ok = True
        except Exception:
            redis_ok = False
    return {
        "status": "ok",
        "redis": redis_ok,
        "session_backend": "redis" if redis_ok else "memory",
    }


@app.get("/")
def index(request: Request):
    # Starlette 1.x: (request, template_name, context) — 순서 바뀌면 dict가 name으로 가서 Jinja 캐시에서 TypeError
    return _templates.TemplateResponse(
        request,
        "index.html",
        {
            "request": request,
            "absolute_base_url": _absolute_base_url(request),
            "app_name": os.getenv("IRMA_APP_TITLE", "IRMA"),
            "app_tagline": os.getenv(
                "IRMA_APP_TAGLINE",
                "민원 처리와 지원·복지 제도를 통합 안내합니다",
            ),
            "code_develop_at": _develop_base_version_label(),
            "code_irma_web_at": _irma_web_head_version_label(),
        },
    )


@app.post("/api/v1/session/new", response_model=dict)
def new_session(response: Response) -> dict[str, str]:
    sid = str(uuid.uuid4())
    response.set_cookie(
        key=SESSION_COOKIE,
        value=sid,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 30,
        path="/",
    )
    _reset_turn_index(sid)
    return {"session_id": sid}


@app.post("/api/v1/chat", response_model=ChatResponseBody)
def chat(
    body: ChatRequestBody,
    response: Response,
    session_id_cookie: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE),
) -> ChatResponseBody:
    sid = session_id_cookie or str(uuid.uuid4())
    if not session_id_cookie:
        response.set_cookie(
            key=SESSION_COOKIE,
            value=sid,
            httponly=True,
            samesite="lax",
            max_age=60 * 60 * 24 * 30,
            path="/",
        )
    turn = _next_turn_index(sid)
    store = _get_state_store()
    try:
        reply = run_turn(
            user_input=body.message.strip(),
            session_id=sid,
            turn_index=turn,
            state_store=store,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"처리 중 오류: {type(e).__name__}: {e}") from e
    sel = _selection_options_after_turn(store, sid)
    return ChatResponseBody(
        reply=reply,
        session_id=sid,
        turn_index=turn,
        selection_options=sel,
    )


# 정적 파일은 다른 라우트 등록 후에 마운트 (일부 환경에서 /static 404 방지)
if _static_dir.is_dir():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")
