"""
main.py --trace-json 결과 배열용 요약 생성.

- 요약 파일은 `evaluation/results/summaries/<stem>.summary.json|md` 에 둔다.
- CLI: python evaluation/trace_summary.py path/to/trace.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from evaluation.results_layout import SUMMARIES_DIR, TRACES_DIR


def _counter_to_dict(c: Counter) -> dict[str, int]:
    return dict(sorted(c.items(), key=lambda x: (-x[1], x[0])))


def summarize_main_trace_traces(traces: List[Mapping[str, Any]], *, source_name: str = "") -> dict[str, Any]:
    """trace JSON 배열(딕셔너리 리스트)에서 집계 구조 생성."""
    n = len(traces)
    status_c: Counter = Counter()
    fu_only = 0
    action_done = 0
    ev_positive = 0
    ev_counts: list[int] = []
    elapsed: list[float] = []
    ds_c: Counter = Counter()
    intent_c: Counter = Counter()
    fu_pred = 0
    selected_nonnull = 0

    per_turn: list[dict[str, Any]] = []

    for t in traces:
        st = str(t.get("session_status") or "")
        status_c[st] += 1
        fo = bool(t.get("follow_up_only"))
        if fo:
            fu_only += 1
        if st == "ACTION_DONE":
            action_done += 1

        ei = int(t.get("evidence_item_count") or 0)
        ev_counts.append(ei)
        if ei > 0:
            ev_positive += 1

        te = t.get("turn_elapsed_sec")
        if te is not None:
            try:
                elapsed.append(float(te))
            except (TypeError, ValueError):
                pass

        pr = t.get("parsed_request")
        if isinstance(pr, dict):
            ds = pr.get("data_source")
            if ds:
                ds_c[str(ds)] += 1
            it = pr.get("intent")
            if it:
                intent_c[str(it)] += 1
            if pr.get("follow_up_needed"):
                fu_pred += 1
            if pr.get("selected_service_id"):
                selected_nonnull += 1

        tops = t.get("evidence_top_service_ids") or []
        if isinstance(tops, list):
            tops_s = ",".join(str(x) for x in tops[:3])
        else:
            tops_s = ""

        flow_ko = "재질문 후 종료" if fo else "검색·답변까지 완료"
        if st and st != "SUPERVISOR_DONE" and st != "ACTION_DONE":
            flow_ko = st

        per_turn.append(
            {
                "line": t.get("script_line_index"),
                "status": st,
                "follow_up_only": fo,
                "flow_label_ko": flow_ko,
                "elapsed_sec": t.get("turn_elapsed_sec"),
                "intent": (pr or {}).get("intent") if isinstance(pr, dict) else None,
                "data_source": (pr or {}).get("data_source") if isinstance(pr, dict) else None,
                "evidence_items": ei,
                "evidence_top3": tops_s or None,
            }
        )

    total_sec = sum(elapsed)
    mean_ev = sum(ev_counts) / n if n else 0.0
    mean_e_when_pos = (
        sum(c for c in ev_counts if c > 0) / max(1, ev_positive) if ev_positive else 0.0
    )

    def pct(num: int) -> float:
        return round(100.0 * num / n, 1) if n else 0.0

    overview = {
        "total_turns": n,
        "stopped_at_supervisor_followup_count": fu_only,
        "stopped_at_supervisor_followup_pct": pct(fu_only),
        "completed_full_pipeline_count": action_done,
        "completed_full_pipeline_pct": pct(action_done),
        "turns_with_evidence_items_count": ev_positive,
        "turns_with_evidence_items_pct": pct(ev_positive),
        "supervisor_marked_follow_up_needed_count": fu_pred,
        "supervisor_marked_follow_up_needed_pct": pct(fu_pred),
    }

    return {
        "source_trace": source_name,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_turns": n,
        "overview": overview,
        "timing": {
            "total_elapsed_sec": round(total_sec, 3),
            "mean_turn_sec": round(total_sec / n, 3) if n else 0.0,
            "min_turn_sec": round(min(elapsed), 3) if elapsed else None,
            "max_turn_sec": round(max(elapsed), 3) if elapsed else None,
        },
        "pipeline": {
            "follow_up_only_turns": fu_only,
            "full_pipeline_turns_action_done": action_done,
            "session_status_counts": _counter_to_dict(status_c),
        },
        "knowledge": {
            "turns_with_evidence_items": ev_positive,
            "mean_evidence_items_all_turns": round(mean_ev, 3),
            "mean_evidence_items_when_nonzero": round(mean_e_when_pos, 3),
        },
        "parsed_request_aggregates": {
            "data_source_counts": _counter_to_dict(ds_c),
            "intent_counts": _counter_to_dict(intent_c),
            "follow_up_needed_true_in_parse": fu_pred,
            "selected_service_id_non_null": selected_nonnull,
        },
        "per_turn": per_turn,
    }


def _format_duration_sec(sec: Optional[float]) -> str:
    if sec is None:
        return "—"
    try:
        s = float(sec)
    except (TypeError, ValueError):
        return "—"
    if s >= 60:
        m, r = divmod(int(round(s)), 60)
        return f"{m}분 {r}초 ({s:.1f}s)"
    return f"{s:.1f}초"


def _pct_bar(pct: float, width: int = 14) -> str:
    p = max(0.0, min(100.0, pct))
    filled = int(round(width * p / 100.0))
    return "█" * filled + "░" * (width - filled)


def _counts_table_markdown(title: str, counts: dict[str, int], total: int) -> list[str]:
    lines = [f"### {title}\n"]
    if not counts:
        lines.append("_(없음)_\n")
        return lines
    lines.append("| 라벨 | 건수 | 비율 |")
    lines.append("|:--|--:|--:|")
    for label, c in counts.items():
        pc = round(100.0 * c / total, 1) if total else 0.0
        lines.append(f"| {label} | {c} | {pc}% |")
    lines.append("")
    return lines


def render_summary_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = []
    n = int(summary.get("n_turns") or 0)
    src = summary.get("source_trace") or ""
    gen = summary.get("generated_at") or ""

    lines.append("# 평가 실행 요약\n")
    lines.append(f"> **Trace 파일**: `{src}`  ")
    lines.append(f"> **요약 생성(UTC)**: {gen}  ")
    lines.append(f"> **총 사용자 발화(턴) 수**: **{n}**\n")

    ov = summary.get("overview") or {}
    lines.append("## 한눈에 보기\n")
    lines.append("| 무엇을 봤나 | 건수 | 비율 | 시각화 |")
    lines.append("|:--|--:|--:|:--|")
    c1 = ov.get("stopped_at_supervisor_followup_count", 0)
    p1 = ov.get("stopped_at_supervisor_followup_pct", 0)
    lines.append(
        f"| Supervisor가 재질문만 하고 끝난 턴 | {c1} | {p1}% | `{_pct_bar(float(p1))}` |"
    )
    c2 = ov.get("completed_full_pipeline_count", 0)
    p2 = ov.get("completed_full_pipeline_pct", 0)
    lines.append(
        f"| DB 검색·최종 답변까지 간 턴 | {c2} | {p2}% | `{_pct_bar(float(p2))}` |"
    )
    c3 = ov.get("turns_with_evidence_items_count", 0)
    p3 = ov.get("turns_with_evidence_items_pct", 0)
    lines.append(
        f"| EvidencePack에 서비스가 1건이라도 잡힌 턴 | {c3} | {p3}% | `{_pct_bar(float(p3))}` |"
    )
    c4 = ov.get("supervisor_marked_follow_up_needed_count", 0)
    p4 = ov.get("supervisor_marked_follow_up_needed_pct", 0)
    lines.append(
        f"| 파싱상 `follow_up_needed`(추가 질문 필요) | {c4} | {p4}% | `{_pct_bar(float(p4))}` |"
    )
    lines.append("")
    lines.append(
        "※ _「재질문만」이 많다_ = 사용자 질문만으로는 부족해 **지역·서류명 등을 더 물어본 뒤** 끊긴 비율입니다. "
        "_「검색·답변까지」_ = Knowledge까지 돌아 **추천 서비스·답변**이 나온 비율입니다.\n"
    )

    t = summary.get("timing") or {}
    lines.append("## 소요 시간\n")
    total_sec = t.get("total_elapsed_sec")
    lines.append(f"- **전체 합계**: {_format_duration_sec(total_sec if total_sec is None else float(total_sec))}")
    lines.append(f"- **턴당 평균**: 약 **{t.get('mean_turn_sec')}**초")
    mn, mx = t.get("min_turn_sec"), t.get("max_turn_sec")
    lines.append(f"- **가장 빠른 턴 / 가장 느린 턴**: {mn}초 / {mx}초\n")

    p = summary.get("pipeline") or {}
    lines.append("## 상태 코드 (기술)\n")
    lines.append("`session_status` 원시 값 — 보통 `SUPERVISOR_DONE`은 재질문 경로, `ACTION_DONE`은 전체 파이프라인 완료입니다.\n")
    sc = p.get("session_status_counts") or {}
    for code, cnt in sorted(sc.items(), key=lambda x: -x[1]):
        pc = round(100.0 * cnt / n, 1) if n else 0.0
        lines.append(f"- `{code}`: **{cnt}**턴 ({pc}%)")
    lines.append("")

    k = summary.get("knowledge") or {}
    lines.append("## DB 검색(EvidencePack) 숫자\n")
    lines.append(f"- 턴당 평균 후보 수(전체 평균): **{k.get('mean_evidence_items_all_turns')}**")
    lines.append(
        f"- 후보가 1건이라도 있었을 때의 평균 건수: **{k.get('mean_evidence_items_when_nonzero')}**\n"
    )

    a = summary.get("parsed_request_aggregates") or {}
    lines.append("## Supervisor가 붙인 라벨 분포\n")
    lines.extend(
        _counts_table_markdown("데이터 출처 (`data_source`)", a.get("data_source_counts") or {}, n)
    )
    lines.extend(_counts_table_markdown("의도 (`intent`)", a.get("intent_counts") or {}, n))
    lines.append(
        f"- **`selected_service_id`가 이미 정해진 턴** (희귀): **{a.get('selected_service_id_non_null')}**\n"
    )

    lines.append("## 턴·별 요약표\n")
    lines.append(
        "| 줄 | 흐름(요약) | 내부상태 | 재질문으로 끝? | 시간(초) | intent | 검색 후보 수 | 상위 service_id(일부) |"
    )
    lines.append("|:--:|:--|:--|:--:|--:|--|--:|--|")
    for row in summary.get("per_turn") or []:
        fu_mark = "예" if row.get("follow_up_only") else "아니오"
        flow = row.get("flow_label_ko") or ""
        top = (row.get("evidence_top3") or "").replace("|", "\\|")
        if len(top) > 48:
            top = top[:45] + "…"
        lines.append(
            "| {line} | {flow} | `{status}` | {fu} | {es} | {intent} | {evid} | {top} |".format(
                line=row.get("line"),
                flow=flow,
                status=row.get("status"),
                fu=fu_mark,
                es=row.get("elapsed_sec"),
                intent=row.get("intent") or "—",
                evid=row.get("evidence_items"),
                top=top or "—",
            )
        )
    lines.append("")
    return "\n".join(lines)


def _trace_source_label(trace_path: Path) -> str:
    try:
        if trace_path.resolve().parent == TRACES_DIR.resolve():
            return f"traces/{trace_path.name}"
    except OSError:
        pass
    return trace_path.name


def write_trace_summary_files(trace_path: Path, traces: List[Mapping[str, Any]]) -> tuple[Path, Path]:
    """`results/summaries/` 에 `<stem>.summary.json` / `.summary.md` 작성. 경로 반환."""
    stem = trace_path.stem
    SUMMARIES_DIR.mkdir(parents=True, exist_ok=True)
    js_path = SUMMARIES_DIR / f"{stem}.summary.json"
    md_path = SUMMARIES_DIR / f"{stem}.summary.md"
    summary = summarize_main_trace_traces(traces, source_name=_trace_source_label(trace_path))

    js_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    md_path.write_text(render_summary_markdown(summary), encoding="utf-8")
    return js_path, md_path


def load_traces_from_path(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("trace 파일은 JSON 배열이어야 합니다.")
    return [x if isinstance(x, dict) else {} for x in data]


def main() -> None:
    parser = argparse.ArgumentParser(description="main trace JSON → summary.json / summary.md")
    parser.add_argument("trace_json", type=str, help="main_trace_*.json 경로")
    args = parser.parse_args()
    p = Path(args.trace_json)
    if not p.is_file():
        raise SystemExit(f"없음: {p}")
    traces = load_traces_from_path(p)
    js, md = write_trace_summary_files(p, traces)
    print(f"written: {js}")
    print(f"written: {md}")


if __name__ == "__main__":
    main()
