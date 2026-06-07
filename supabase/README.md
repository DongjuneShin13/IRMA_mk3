# Supabase 설정

## match_services 함수

1. Supabase 대시보드 → **SQL Editor** 이동
2. `match_services.sql` 파일 **전체**를 복사하여 붙여넣기
3. **Run** 실행

기존에 `match_services`가 `id bigint` 를 반환하던 버전이 있으면, 스크립트 상단의 `DROP FUNCTION` 이 제거한 뒤 새 정의가 생성됩니다.

### 전제 조건

- `pgvector` 확장 활성화 (`create extension if not exists vector;`)
- OpenAI `text-embedding-3-small` (1536 차원)과 동일 차원의 `embedding` 컬럼

### SUBSIDY (`subsidy_detail`, 앱 기본 `p_table_name`)

- **PK** `key` (text, 예: `SUBSIDY_123`)
- **시맨틱 검색**에 사용: `embedding vector(1536)` (NOT NULL 인 행만 매칭)
- RPC는 영문 컬럼을 한글 별칭으로 맞춥니다:  
  `service_summary` → `서비스명`, `service_target_region` → `광역`,  
  `required_documents` → `구비서류`, `application_channel` → `신청수단`,  
  검색용 텍스트는 `service_summary` / `service_purpose` / `internal_project_name` 를 합성합니다.

### 레거시 (`subsidy_services`, `complaint_services`)

- **PK** 숫자 `id` — 반환 시 `text` 로 캐스팅되어 앱과 동일한 JSON 형태로 맞춥니다.
- 한글 컬럼: `서비스명`, `검색용_통합텍스트`, `광역`, `기초`, `구비서류`, `신청수단`, `embedding`

### 권한

RPC가 클라이언트에서 실패하면 Supabase SQL에서 다음을 확인할 수 있습니다 (이미 열려 있으면 생략).

```sql
grant execute on function match_services(vector(1536), double precision, integer, text, text, text)
  to anon, authenticated, service_role;
```
