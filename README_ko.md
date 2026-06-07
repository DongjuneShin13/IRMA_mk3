# IRMA: 통합 행정·복지 안내 멀티에이전트 시스템

**팀:** 연세대학교 데이터사이언스랩(DSL) · NLP2 모델링팀

**소속:** 연세대학교 데이터사이언스랩(DSL)

### *"한 번의 질문으로, 맞는 공공 서비스를."*

**IRMA**(**I**ntegrated **R**esponse for **M**ulti-domain **A**dministration)는 **민원 처리**와 **지원·복지 제도** 질문을 하나의 대화형 인터페이스로 안내하는 **멀티에이전트 LLM 시스템**입니다.

**Supervisor → Knowledge → Action** 에이전트 오케스트레이션, **Supabase 시맨틱·텍스트 인덱스 검색**, 민원용 구문 우선(phrase-first) 재랭킹, **FastAPI 웹 UI**를 결합하여 자연어 질문을 구조화된 서비스 조회와 근거 기반 답변으로 변환합니다.

---

## 프로젝트 개요 (Project Overview)

| 항목 | 설명 |
|------|------|
| **제목** | IRMA — 통합 행정·복지 안내 |
| **팀** | DSL NLP2 모델링팀 (연세대학교) |
| **목표** | 민원·지원·복지 관련 시민 질문에 정확하고 근거 있는 다턴 안내 제공 |
| **핵심 구성** | Supervisor Agent · Knowledge Agent · Action Agent · NLPMappingTool(Supabase) · FastAPI 웹 UI |
| **데이터 소스** | 민원 서비스(COMPLAINT) · 지원·복지 프로그램(SUBSIDY) |
| **LLM** | OpenAI GPT-4.1-mini (파싱 및 답변 생성) |
| **임베딩** | OpenAI `text-embedding-3-small` (pgvector 시맨틱 검색) |

---

## 파이프라인 개요 (Pipeline)

### 1️⃣ Supervisor Agent — 의도 파싱 및 재질문

- 사용자 발화를 구조화된 **`ParsedUserRequest`** (JSON)로 변환합니다.
- **데이터 소스**(`COMPLAINT` / `SUBSIDY`), **의도**(조회, 자격, 구비서류, 비용 등), **지역**, **사용자 프로필**을 분류합니다.
- 정보가 부족하면 **재질문(follow-up)** 을 생성합니다.
- **멀티턴 맥락**을 처리합니다: 이전 후보 목록에서의 선택, 키워드 유지, 페르소나 기반 질의 정제.

📁 **주요 파일**
- `agents/supervisor_agent.py`
- `config/prompts.py`

> Supervisor는 *라우터이자 대화 관리자* 역할을 하며, 재질문·검색·답변 중 어떤 경로로 갈지 결정합니다.

---

### 2️⃣ Knowledge Agent — DB 검색

- `ParsedUserRequest`를 **`NLPMappingTool`** 로 Supabase 레코드에 매핑합니다.
- **지원(SUBSIDY):** `match_services` RPC 시맨틱 검색 + 지역 가중 재랭킹.
- **민원(COMPLAINT):** 구문 우선 텍스트 인덱스 검색 + 정수 가중치 재랭킹.
- **`EvidencePack`** 을 반환합니다 — 순위가 매겨진 후보 서비스, 매칭 근거, 구비서류·신청수단 등 상세 필드.

📁 **주요 파일**
- `agents/knowledge_agent.py`
- `tools/nlp_mapping_tool.py`
- `supabase/match_services.sql`

> Knowledge는 *근거(evidence) 계층*입니다. 모든 답변은 DB 레코드에 기반하며, 자유 생성(hallucination)을 최소화합니다.

---

### 3️⃣ Action Agent — 근거 기반 답변 생성

- `ParsedUserRequest` + `EvidencePack`을 받아 최종 **`ActionResult`** 를 생성합니다.
- **후보 2개 이상:** 번호 목록을 제시하고 사용자 선택을 요청합니다.
- **후보 1개 / 상세 조회:** DB 필드(구비서류, 신청 채널, 대상)를 인용해 자연어로 안내합니다.
- 필요 시 **Brave Search** 스니펫으로 외부 맥락을 보강합니다 (`tools/external_search_tool.py`).

📁 **주요 파일**
- `agents/action_agent.py`
- `config/prompts.py`

> Action Agent는 *표현(presentation) 계층*입니다. 구조화된 근거를 시민 친화적 안내로 변환합니다.

---

### 4️⃣ 웹 인터페이스 — FastAPI 채팅 UI

- 쿠키 기반 세션 ID로 `POST /api/v1/chat` 대화 API를 제공합니다.
- 후보가 여러 개일 때 **선택 버튼 UI**를 표시합니다.
- **Redis** 백엔드로 프로세스 간 세션 유지가 가능합니다(선택).
- 로컬 실행: `python -m web` → **http://127.0.0.1:8080**

📁 **주요 파일**
- `web/app.py`, `web/templates/index.html`, `web/static/`

---

## 환경 설정 (Environment Setup)

### 요구 사항

- Python **3.12+** 권장
- 민원·지원 테이블 및 `match_services` RPC가 설정된 Supabase 프로젝트
- OpenAI API 키

### 설치 및 실행

```bash
cd IRMA_mk3/IRMA_mk2
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # API 키 입력
python -m web                      # 웹 UI: http://127.0.0.1:8080
```

**터미널(CLI) 모드:**

```bash
python main.py
```

### 환경 변수 (`.env`)

| 변수 | 필수 | 설명 |
|------|------|------|
| `OPENAI_API_KEY` | 예 | LLM 및 임베딩 호출 |
| `SUPABASE_URL` | 예 | Supabase 프로젝트 URL |
| `SUPABASE_ANON_KEY` 또는 `SUPABASE_SERVICE_ROLE_KEY` | 예 | PostgREST 접근 |
| `BRAVE_API_KEY` | 아니오 | 외부 검색 보조 |
| `REDIS_URL` | 아니오 | 세션 저장(기본: 인메모리) |

전체 템플릿은 `.env.example`을 참고하세요. **실제 키가 담긴 `.env`는 절대 커밋하지 마세요.**

---

## 시연 영상 (Demo)

웹 UI 최종 시연 영상: **[IRMA testing.mp4 (Google Drive)](https://drive.google.com/file/d/1pMZIDWakg9L7Wx456A4ENx8K8I7pa1ul/view?usp=sharing)**

---

## 평가 결과 (Output / Evaluation)

IRMA는 `service_id`, `data_source`, `intent`, 재질문 여부 등이 라벨링된 **민원·지원 골드셋**으로 평가되었습니다.

### NLP 재랭킹 튜닝 (Knowledge 검색)

**300개 질의** 평가셋에서 재랭킹 정수 가중치 그리드 서치 결과:

| 지표 | 최적 튜닝 결과 |
|------|----------------|
| **Hit@1** | **50.7%** |
| **Hit@5** | **73.0%** |
| **Mean Top-1 F1** | 50.7% |
| **Mean Top-k F1** | 25.8% |

주요 튜닝 인사이트:
- 민원 텍스트 인덱스에 **구문 우선(phrase-first) 게이팅**을 적용해 순위 안정성을 높였습니다.
- 지역 가중치(`region_metro_hit`, `region_district_hit`)가 지원(subsidy) 검색 정확도를 개선했습니다.
- 군 복무·청년 등 **특수 조건 보너스**가 대상 특화 프로그램의 누락을 줄였습니다.

### End-to-End 파이프라인 평가

**Supervisor → Knowledge → Action** 전체 파이프라인을 다음 기준으로 평가했습니다:

| 평가 축 | 측정 내용 |
|---------|-----------|
| **파싱 정확도** | `data_source`, `intent`, 재질문 필요 여부 vs. 정답 라벨 |
| **검색 정확도** | 골드 `service_id`가 top-k evidence에 포함되는지 |
| **대화 행동** | 적절한 재질문 vs. 성급한 답변 |
| **답변 품질** | 최종 응답에서 DB 필드 인용 여부 |

배치 평가는 `main.py --script` + `--trace-json`으로 턴별 trace를 수집하고, `evaluation/trace_summary.py`로 요약했습니다.

---

## 저장소 구조 (Repository Structure)

```
IRMA_mk3/IRMA_mk2/
├── main.py                     # CLI 및 스크립트 모드 진입점
├── requirements.txt
├── .env.example                # 환경 변수 템플릿 (비밀값 없음)
│
├── agents/                     # 멀티에이전트 파이프라인
│   ├── supervisor_agent.py     #   1. 파싱·재질문
│   ├── knowledge_agent.py      #   2. DB 검색
│   └── action_agent.py         #   3. 답변 생성
│
├── tools/                      # 검색 도구·스키마
│   ├── nlp_mapping_tool.py     #   Supabase 검색 + 재랭킹
│   ├── external_search_tool.py #   Brave Search (선택)
│   └── schemas.py              #   Pydantic 모델
│
├── infra/                      # 오케스트레이션·상태
│   ├── manager.py              #   run_turn() 파이프라인
│   ├── state_store.py          #   인메모리 세션/케이스 저장
│   ├── redis_state_store.py    #   Redis 세션 저장 (선택)
│   ├── pii_masker.py           #   전화번호 마스킹
│   └── logging_tool.py         #   JSON 구조화 로그
│
├── config/
│   ├── prompts.py              #   에이전트 시스템 프롬프트
│   └── settings.yaml           #   모델명, top_k 등
│
├── web/                        # FastAPI 웹 UI
│   ├── app.py
│   ├── templates/index.html
│   └── static/                 #   로고, 아바타, OG 이미지
│
├── supabase/
│   ├── match_services.sql      #   pgvector RPC 정의
│   └── README.md               #   DB 설정 가이드
│
└── evaluation/                 # trace 요약 유틸 (스크립트 모드)
    ├── trace_summary.py
    └── results_layout.py
```

---

## 보안·개인정보 (Security & Privacy)

- 본 저장소에는 **API 키·자격 증명이 포함되어 있지 않습니다.**
- `.env`는 `.gitignore`에 등록되어 있으며, placeholder만 있는 `.env.example`만 제공됩니다.
- 사용자 전화번호는 `infra/pii_masker.py`로 로그 기록 전 마스킹됩니다.
- Supabase 자격 증명은 실행 시 평가자가 직접 `.env`에 설정해야 합니다.

---

## 면책 조항 (Disclaimer)

본 프로젝트는 연세대학교 데이터사이언스랩(DSL) 산하 **학술·비상업 목적**으로 수행되었습니다. 공공 서비스 데이터는 연구·시연용으로만 사용되었으며, 생성된 안내는 **참고용**이며 공식 행정 안내를 대체하지 않습니다.

---

## 참고 문헌 (References)

### 프레임워크·라이브러리

- **LangChain** — [langchain-ai/langchain](https://github.com/langchain-ai/langchain)
- **FastAPI** — [tiangolo/fastapi](https://github.com/tiangolo/fastapi)
- **OpenAI Python SDK** — [openai/openai-python](https://github.com/openai/openai-python)
- **Supabase PostgREST** — [supabase/postgrest-py](https://github.com/supabase/postgrest-py)

### 모델

- **GPT-4.1-mini** — 에이전트 파싱·생성용 OpenAI 채팅 모델
- **text-embedding-3-small** — 시맨틱 서비스 검색용 OpenAI 임베딩 모델

### 검색·인프라

- **pgvector** — PostgreSQL 벡터 유사도 검색
- **Brave Search API** — 선택적 외부 웹 검색 보강
- **Redis** — 웹 배포 시 선택적 세션 영속화

### 관련 문서

- `supabase/README.md` — DB 스키마 및 RPC 설정
- `web/app.py` 모듈 docstring — 웹 서버 설정 옵션

---

**English version:** [README.md](README.md)
