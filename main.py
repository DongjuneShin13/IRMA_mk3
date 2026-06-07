"""
IRMA_mk2 민원 멀티에이전트 - 터미널 대화 모드 및 스크립트(평가) 모드.

실행:
  python main.py                          # 대화형 (exit / quit 로 종료)
  python main.py --script turns.txt       # 파일의 각 줄을 사용자 발화로 순서 실행
  python main.py --script turns.txt --trace-json trace.json --quiet
  python main.py --script turns.txt --trace-json t.json --fresh-session-each-line --quiet
  python main.py --script turns.txt \\
    --trace-json trace.json --fresh-session-each-line --quiet

스크립트 모드: `--script` 로 입력을 자동화하고 `--trace-json` 으로 턴별 파싱·증거 스냅샷을 저장한다.
`--fresh-session-each-line` 은 **매 질문을 새 세션(독립 케이스)** 으로 실행한다.
줄 단위 로그는 기존 `log_step`(JSON line)이며, `--quiet` 시 IRMA_LOG_STEPS=0 으로 끈다.
Supabase 본테이블 조회 단계 추적: 터미널에서 `set IRMA_DEBUG_DB=1`(cmd) 또는 `$env:IRMA_DEBUG_DB='1'`(PowerShell) 후 실행하면 stderr에 [DB trace] 가 출력된다.
레거시 민원 본테이블만 `$env:IRMA_COMPLAINT_LOOKUP_COLUMNS='컬럼1,컬럼2'` 로 보조 조회 컬럼을 줄 수 있다(기본 비움).
스크립트 모드에서는 턴마다 `[script] i/n (%) …` 진행 한 줄을 항상 출력한다.
`--trace-json` 을 쓰면 **매 턴 성공 직후** 같은 파일을 덮어써, 중간 실패 시에도 완료된 턴까지 보존된다.
같은 stem으로 **`*.summary.json`**, **`*.summary.md`** 가 기본 함께 갱신된다 (`--no-trace-summary` 로 끔).
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from pathlib import Path

from dotenv import load_dotenv

# .env 로드 (프로젝트 루트)
load_dotenv(Path(__file__).resolve().parent / ".env")

from infra.manager import run_turn, run_turn_traced  # noqa: E402
from evaluation.trace_summary import write_trace_summary_files  # noqa: E402


def _read_script_lines(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    out: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        out.append(s)
    return out


def _flush_trace_json(path: Path, traces: list[dict]) -> None:
    """trace 배열을 디스크에 기록. `default=str`로 직렬화 어려운 값도 막는다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(traces, ensure_ascii=False, indent=2, default=str)
    path.write_text(body, encoding="utf-8")


def _flush_trace_bundle(
    trace_path: Path,
    traces: list[dict],
    *,
    write_summary: bool,
) -> tuple[Path | None, Path | None]:
    """trace JSON 저장 + (기본) 같은 stem의 `.summary.json` / `.summary.md` 갱신."""
    _flush_trace_json(trace_path, traces)
    if not write_summary:
        return None, None
    return write_trace_summary_files(trace_path, traces)


def _run_script_mode(
    script_path: Path,
    trace_json: Path | None,
    quiet: bool,
    *,
    fresh_session_each_line: bool,
    write_trace_summary: bool,
) -> None:
    if quiet:
        os.environ["IRMA_LOG_STEPS"] = "0"
        os.environ["IRMA_QUIET_INNER"] = "1"

    session_id = str(uuid.uuid4())
    lines = _read_script_lines(script_path)
    if not lines:
        raise SystemExit(f"스크립트에 실행할 줄이 없습니다: {script_path}")

    traces: list[dict] = []
    mode = "fresh_session_per_line" if fresh_session_each_line else "single_session"
    print(f"[script] {len(lines)}줄, mode={mode}, session_id={session_id}", flush=True)
    summary_note = " + summary(.json/.md)" if trace_json and write_trace_summary else ""
    if trace_json is not None:
        print(
            f"[script] 턴마다 trace 갱신: {trace_json}{summary_note}",
            flush=True,
        )
        _flush_trace_bundle(trace_json, [], write_summary=write_trace_summary)

    n = len(lines)
    try:
        for line_index, user_input in enumerate(lines, start=1):
            if fresh_session_each_line:
                session_id = str(uuid.uuid4())
                turn_index = 1
            else:
                turn_index = line_index
            t0 = time.perf_counter()
            trace = run_turn_traced(user_input=user_input, session_id=session_id, turn_index=turn_index)
            elapsed = time.perf_counter() - t0
            rec = trace.to_dict()
            rec["script_line_index"] = line_index
            rec["fresh_session_each_line"] = fresh_session_each_line
            rec["turn_elapsed_sec"] = round(elapsed, 3)
            traces.append(rec)

            if trace_json is not None:
                _flush_trace_bundle(trace_json, traces, write_summary=write_trace_summary)

            pct = 100.0 * line_index / n
            phase = "재질문" if trace.follow_up_only else "파이프라인완료"
            preview = user_input.replace("\n", " ").strip()
            if len(preview) > 72:
                preview = preview[:72] + "…"
            print(
                f"[script] {line_index}/{n} ({pct:.1f}%) {phase} {elapsed:.1f}s | {preview}",
                flush=True,
            )

            if not quiet:
                print(f"\n[{line_index}/{n}] 당신> {user_input}")
                print(f"에이전트> {trace.reply}\n")

    except KeyboardInterrupt:
        if trace_json is not None and traces:
            js, md = _flush_trace_bundle(trace_json, traces, write_summary=write_trace_summary)
            print(
                f"\n[script] KeyboardInterrupt: {len(traces)}턴까지 저장 → {trace_json}",
                flush=True,
            )
            if js and md:
                print(f"[script] summary → {js.name}, {md.name}", flush=True)
        raise SystemExit(130) from None
    except Exception:
        if trace_json is not None and traces:
            js, md = _flush_trace_bundle(trace_json, traces, write_summary=write_trace_summary)
            print(
                f"\n[script] 오류 발생: {len(traces)}턴까지 저장 → {trace_json}",
                flush=True,
            )
            if js and md:
                print(f"[script] summary → {js.name}, {md.name}", flush=True)
        raise

    if trace_json is not None:
        js, md = _flush_trace_bundle(trace_json, traces, write_summary=write_trace_summary)
        print(f"[script] trace 최종 저장: {trace_json} ({len(traces)}턴)", flush=True)
        if js and md:
            print(f"[script] summary: {js} , {md}", flush=True)
    elif quiet:
        print(json.dumps(traces, ensure_ascii=False, indent=2, default=str), flush=True)


def _run_interactive() -> None:
    session_id = str(uuid.uuid4())
    turn_index = 0

    print("=" * 50)
    print("IRMA 민원 멀티에이전트")
    print("민원/지원 관련 질문을 해 주세요. (exit 입력 시 종료)")
    print("=" * 50)

    while True:
        try:
            user_input = input("\n당신> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n종료합니다.")
            break

        if user_input.lower() in ("exit", "quit", "q"):
            print("\n종료합니다.")
            break

        if not user_input:
            continue

        turn_index += 1
        try:
            answer = run_turn(user_input=user_input, session_id=session_id, turn_index=turn_index)
            print(f"\n에이전트> {answer}")
        except Exception as e:
            print(f"\n[오류] {type(e).__name__}: {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="IRMA 멀티에이전트 대화 / 스크립트 평가")
    parser.add_argument(
        "--script",
        type=str,
        default=None,
        help="한 줄에 한 발화(사용자 입력). # 시작 줄·빈 줄은 무시.",
    )
    parser.add_argument(
        "--trace-json",
        type=str,
        default=None,
        help="턴별 대화·파싱 스냅샷 JSON 배열 저장 경로 (--script 와 함께 권장).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="log_step JSON·매니저 [DB] print만 끔. 턴 진행 한 줄은 계속 출력, 당신>/에이전트> 전문은 출력 안 함.",
    )
    parser.add_argument(
        "--fresh-session-each-line",
        action="store_true",
        help="스크립트 각 줄을 새 세션(새 case)으로 실행. XLSX 한 행당 독립 평가에 사용.",
    )
    parser.add_argument(
        "--no-trace-summary",
        action="store_true",
        help="--trace-json 사용 시 기본으로 같이 쓰는 .summary.json / .summary.md 를 만들지 않음.",
    )
    args = parser.parse_args()

    if args.script:
        sp = Path(args.script)
        if not sp.is_file():
            raise SystemExit(f"파일 없음: {sp}")
        tp = Path(args.trace_json) if args.trace_json else None
        _run_script_mode(
            sp,
            tp,
            quiet=args.quiet,
            fresh_session_each_line=args.fresh_session_each_line,
            write_trace_summary=not args.no_trace_summary,
        )
    else:
        if args.trace_json:
            print("--trace-json 은 --script 와 함께 사용하세요. 대화형에서는 무시합니다.", flush=True)
        if args.quiet:
            print("--quiet 는 --script 와 함께 사용하세요.", flush=True)
        _run_interactive()


if __name__ == "__main__":
    main()
