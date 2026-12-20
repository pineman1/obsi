"""8단계: 리포트(마크다운) 조립 — 항해 경로 + 나침반 기여도 + 핵심 키 + 출처."""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Optional

from .contribution import ContributionResult
from .insight import InsightResult
from .navigation import STOP_REASONS_KO, NavResult

_FORBIDDEN_CHARS_RE = re.compile(r'[\\/:*?"<>|\r\n]')


def _route_line(result: NavResult, start_label: str, end_label: str) -> str:
    parts = [start_label] + [f"[{s.phase}] {s.title}" for s in result.steps] + [end_label]
    return " → ".join(parts)


def _contribution_table(contrib: ContributionResult) -> list[str]:
    if not contrib.rows:
        return ["_경로가 비어 있어 기여도를 계산할 수 없습니다._"]
    lines = ["| 노트 | 유형 | 이득(°) | 기여도(%) | 정렬도 |", "|---|---|---:|---:|---:|"]
    for r in contrib.rows:
        gain_cell = f"{r.gain_deg:+.1f}" + (f" ({r.label})" if r.label else "")
        lines.append(f"| {r.title} | {r.phase} | {gain_cell} | {r.pct:.1f} | {r.alignment:+.2f} |")
    if contrib.no_positive_gain:
        lines.append("\n> ⚠ 목표에 가까워진 스텝이 없습니다 (모든 이득이 0 이하).")
    return lines


def render_report(
    question: str,
    result: NavResult,
    contrib: ContributionResult,
    insight: Optional[InsightResult],
    mode: str,                       # "V1" | "V2"
    goal: Optional[str] = None,
) -> str:
    """항해 결과를 마크다운 리포트로 조립한다. insight가 None이면 핵심 키 섹션을 생략한다."""
    lines: list[str] = [f"# 항해 리포트 ({mode})", ""]
    lines.append(f"- **질문**: {question}")
    if goal:
        lines.append(f"- **목표 조건**: {goal}")
    lines.append(f"- **모드**: {mode}")
    lines.append(f"- **중단 사유**: {STOP_REASONS_KO.get(result.stop_reason, result.stop_reason)}")
    lines.append("")

    lines.append("## 항해 경로")
    end_label = "g*" if mode == "V1" else "목표"
    if result.steps:
        lines.append(_route_line(result, "질문", end_label))
    else:
        lines.append("_이동한 노트가 없습니다._")
    lines.append("")

    if mode == "V1" and result.synthesized_goal:
        sg = result.synthesized_goal
        lines.append("## 합성 목표 (g*)")
        lines.append(f"- 질문과의 각도: {sg['angle_q_g_deg']:.1f}°")
        if sg.get("nearest_notes"):
            near = ", ".join(f"{n} ({c:.2f})" for n, c in sg["nearest_notes"])
            lines.append(f"- g*에 가까운(아직 방문하지 않은) 노트: {near}")
        lines.append("")

    lines.append("## 나침반 기여도")
    lines.extend(_contribution_table(contrib))
    lines.append("")

    lines.append("## 핵심 키")
    if insight is None:
        lines.append("_핵심 키를 생성하지 않았습니다 (--no-key)._")
    elif not result.steps:
        lines.append("_경로가 비어 있어 핵심 키를 생성할 수 없습니다._")
    elif insight.refused:
        lines.append(insight.text or "_근거가 부족해 핵심 키를 생성하지 못했습니다._")
    else:
        lines.append(insight.text)
        s = insight.summary
        lines.append("")
        lines.append(
            f"> 검증: 전체 {s.n_sentences}문장 중 지지 {s.supported} / 부분지지 {s.partial} / "
            f"불일치 {s.unsupported} / 미검증 {s.unchecked} / 인용누락 {s.uncited}"
            + (f" / 제거됨 {s.removed}" if s.removed else "")
        )
    lines.append("")

    lines.append("## 출처")
    sources = insight.sources if insight else []
    if sources:
        lines.append("| 번호 | 제목 | 경로 |")
        lines.append("|---:|---|---|")
        for s in sources:
            lines.append(f"| {s.index} | {s.title} | {s.note_path} |")
    else:
        lines.append("_출처가 없습니다._")

    return "\n".join(lines) + "\n"


def slugify(question: str, max_len: int = 20) -> str:
    """파일명에 쓸 수 있도록 질문 앞부분을 다듬는다. 한글은 그대로 두고 OS 금지 문자만 치환한다."""
    q = unicodedata.normalize("NFC", question.strip())[:max_len]
    q = _FORBIDDEN_CHARS_RE.sub("_", q)
    q = re.sub(r"\s+", " ", q).strip().strip(".")
    return q or "질문"


def report_filename(question: str, now: Optional[datetime] = None) -> str:
    now = now or datetime.now()
    return f"{now.strftime('%Y%m%d-%H%M')}_{slugify(question)}.md"


def save_report(text: str, question: str, report_dir: Path, now: Optional[datetime] = None) -> Path:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / report_filename(question, now)
    path.write_text(text, encoding="utf-8")
    return path
