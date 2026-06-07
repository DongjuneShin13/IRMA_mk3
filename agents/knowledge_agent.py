from __future__ import annotations

# Retrieval: NLPMappingTool — index→light→detail→EvidencePack (텍스트 인덱스만).
from langchain_core.runnables import RunnableLambda

from tools.nlp_mapping_tool import NLPMappingTool
from tools.schemas import EvidencePack, ParsedUserRequest, infer_data_source_from_service_id


def _knowledge_fn(inputs: dict) -> EvidencePack:
    parsed_request: ParsedUserRequest = inputs["parsed_request"]
    config = inputs.get("config") or {}

    tool = NLPMappingTool(config=config)

    # 사용자가 이전 후보군 중 하나를 선택해 상세 조회 요청한 경우
    if parsed_request.selected_service_id:
        inferred = infer_data_source_from_service_id(parsed_request.selected_service_id)
        data_source = (parsed_request.data_source or "").strip() or None
        if inferred:
            data_source = inferred
        elif not data_source:
            data_source = "SUBSIDY"
        item = tool.fetch_service_detail(
            service_id=parsed_request.selected_service_id,
            data_source=data_source,
        )
        if item:
            return EvidencePack(
                parsed_request=parsed_request,
                items=[item],
                mapping_summary=f"선택된 서비스 상세: {item.service.name}",
            )
        # 조회 실패 시 기존 검색으로 폴백
        return tool.map_request_to_services(parsed_request)

    return tool.map_request_to_services(parsed_request)


knowledge_chain = RunnableLambda(_knowledge_fn)

