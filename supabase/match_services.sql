-- 시맨틱 검색 + 지역 필터링 (match_services)
-- Supabase SQL Editor에서 전체를 실행하세요.
--
-- p_table_name = 'subsidy_detail'  → 영문 컬럼 + PK key (앱 기본)
-- 그 외 (예: subsidy_services, complaint_services) → 한글 컬럼 + 숫자 id (레거시)
--
-- subsidy_detail 필수: embedding vector(1536), key (text)
-- 레거시 테이블 필수: id, "서비스명", "검색용_통합텍스트", "광역", "기초", "구비서류", "신청수단", embedding

-- 반환 id 타입을 text 로 통일했으므로 기존 함수와 충돌 시 먼저 제거됩니다.
drop function if exists match_services(vector(1536), double precision, integer, text, text, text, text);
drop function if exists match_services(vector(1536), double precision, integer, text, text, text);

create or replace function match_services (
  query_embedding vector(1536),
  match_threshold double precision,
  match_count integer,
  p_metropolitan text default null,
  p_district text default null,
  p_table_name text default 'subsidy_detail',
  p_query_text text default null
)
returns table (
  id text,
  "서비스명" text,
  "검색용_통합텍스트" text,
  "광역" text,
  "기초" text,
  "구비서류" text,
  "신청수단" text,
  similarity double precision
)
language plpgsql
stable
as $$
begin
  if p_table_name = 'subsidy_detail' then
    return query
    with q as (
      select trim(coalesce(p_query_text, '')) as qtxt
    )
    select
      s.key::text as id,
      coalesce(s.service_summary::text, '') as "서비스명",
      coalesce(
        nullif(trim(coalesce(s.service_summary::text, '')), ''),
        nullif(trim(coalesce(s.service_purpose::text, '')), ''),
        nullif(trim(coalesce(s.internal_project_name::text, '')), ''),
        ''
      ) as "검색용_통합텍스트",
      coalesce(s.service_target_region::text, '') as "광역",
      null::text as "기초",
      coalesce(s.required_documents::text, '') as "구비서류",
      coalesce(s.application_channel::text, '') as "신청수단",
      (
        (1 - (s.embedding <=> query_embedding))
        + case
            when q.qtxt <> '' and coalesce(s.support_target, '') ilike '%' || q.qtxt || '%' then 0.10
            when q.qtxt <> '' and coalesce(s.eligibility_requirements, '') ilike '%' || q.qtxt || '%' then 0.08
            when q.qtxt <> '' and coalesce(s.service_summary, '') ilike '%' || q.qtxt || '%' then 0.06
            else 0
          end
      )::double precision as similarity
    from subsidy_detail s
    cross join q
    where s.embedding is not null
      and (1 - (s.embedding <=> query_embedding)) > match_threshold
      and (
        p_metropolitan is null
        or trim(p_metropolitan) = ''
        or s.service_target_region ilike '%' || trim(p_metropolitan) || '%'
      )
      -- p_district: subsidy_detail 에 기초(구/군) 전용 컬럼이 있으면 여기서 필터 추가
    order by similarity desc, s.embedding <=> query_embedding asc
    limit match_count;
  else
    return query
    execute format($fmt$
      select
        s.id::text,
        s."서비스명",
        s."검색용_통합텍스트",
        s."광역",
        s."기초",
        s."구비서류",
        s."신청수단",
        (1 - (s.embedding <=> $1))::double precision as similarity
      from %I s
      where
        s.embedding is not null
        and ($2 is null or s."광역" = $2)
        and ($3 is null or s."기초" = $3)
        and (1 - (s.embedding <=> $1)) > $4
      order by (1 - (s.embedding <=> $1)) desc
      limit $5
    $fmt$, p_table_name)
    using query_embedding, p_metropolitan, p_district, match_threshold, match_count;
  end if;
end;
$$;

grant execute on function match_services(vector(1536), double precision, integer, text, text, text, text)
  to anon, authenticated, service_role;
