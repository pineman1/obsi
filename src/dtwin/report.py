"""재작성 4/5: 연상 탐색 리포트(마크다운) 조립 — 입력/출력 키워드 + 설정 + 정렬된 문장 + 트리 + 통계.

옛 report.py(항해 경로 + 나침반 기여도 + 핵심 키)를 새 파이프라인(walk -> compose)에 맞춰 다시 작성했다.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from .compose import ComposeResult, LeafResult
from .walk import Node, WalkParams, WalkResult

_FORBIDDEN_CHARS_RE = re.compile(r'[\\/:*?"<>|\r\n]')


@dataclass
class ReportParams:
    input_keywords: list[str]
    output_keywords: list[str]
    walk_params: WalkParams = field(default_factory=WalkParams)


def _path_line(path: list[Node]) -> str:
    parts = [path[0].title]
    for node in path[1:]:
        kw = node.bridge_term or "?"
        parts.append(f"—({kw})→")
        parts.append(node.title)
    return " ".join(parts)


def _leaf_badges(leaf: LeafResult) -> str:
    badges = []
    if leaf.sentence.fallback:
        badges.append("폴백")
    if leaf.weak_bridges:
        badges.append(f"약한 다리 {leaf.weak_bridges}개")
    return f" _({', '.join(badges)})_" if badges else ""


def _render_sentences(composed: ComposeResult) -> list[str]:
    lines = ["## 정렬된 문장", ""]
    prev_group_path: Optional[tuple] = None
    for rank, leaf_id in enumerate(composed.ordered_leaf_ids, 1):
        leaf = composed.leaves[leaf_id]
        group_path = tuple(n.parent_id for n in leaf.path[:-1])
        if prev_group_path is not None and group_path != prev_group_path:
            lines.append("---")
        prev_group_path = group_path
        lines.append(f"{rank}. {leaf.sentence.text}{_leaf_badges(leaf)}")
        lines.append(f"   경로: {_path_line(leaf.path)}")
        lines.append("")
    return lines


def _render_tree(result: WalkResult) -> list[str]:
    lines = ["## 트리", ""]

    def recurse(node_id: int, depth: int) -> None:
        node = result.nodes[node_id]
        indent = "  " * depth
        if node.parent_id is None:
            lines.append(f"{indent}- {node.title}")
        else:
            judge = f"{node.judge_score:.1f}" if node.judge_score is not None else "-"
            lines.append(
                f"{indent}- └─({node.bridge_term})→ {node.title} "
                f"[판단 {judge}/임베딩 {node.embed_score:.2f}]"
            )
        for cid in node.children_ids:
            recurse(cid, depth + 1)

    for root_id in result.roots:
        recurse(root_id, 0)
    lines.append("")
    return lines


def _render_stats(result: WalkResult, composed: ComposeResult) -> list[str]:
    lines = ["## 통계", ""]
    lines.append(f"- 잎 개수: {len(result.leaves)}")
    lines.append(f"- dead-end: {len(result.dead_ends)}")
    lines.append(
        f"- 탐색 LLM 호출 {result.stats.llm_calls} / 캐시 적중 {result.stats.cache_hits} / "
        f"폴백 {result.stats.fallbacks}"
    )
    lines.append(
        f"- 문장·정렬 LLM 호출 {composed.stats.llm_calls} / 캐시 적중 {composed.stats.cache_hits} / "
        f"폴백 {composed.stats.fallbacks}"
    )
    if result.warnings:
        lines.append("")
        lines.append("### 경고")
        for w in result.warnings:
            lines.append(f"- {w}")
    return lines


def render_report(params: ReportParams, walk_result: WalkResult, composed: ComposeResult) -> str:
    """연상 탐색 결과를 마크다운 리포트로 조립한다."""
    p = params.walk_params
    lines: list[str] = ["# 연상 탐색 리포트", ""]
    lines.append(f"- **입력 키워드**: {', '.join(params.input_keywords)}")
    lines.append(f"- **아웃풋 키워드**: {', '.join(params.output_keywords)}")
    lines.append(f"- **설정**: N0={p.n0}, r={p.r}, depth={p.depth}, judge_weight={p.judge_weight}")
    lines.append("")

    lines.extend(_render_sentences(composed))
    lines.extend(_render_tree(walk_result))
    lines.extend(_render_stats(walk_result, composed))

    return "\n".join(lines) + "\n"


def slugify(text: str, max_len: int = 20) -> str:
    """파일명에 쓸 수 있도록 앞부분을 다듬는다. 한글은 그대로 두고 OS 금지 문자만 치환한다."""
    s = unicodedata.normalize("NFC", text.strip())[:max_len]
    s = _FORBIDDEN_CHARS_RE.sub("_", s)
    s = re.sub(r"\s+", " ", s).strip().strip(".")
    return s or "키워드"


def report_filename(input_keywords: list[str], now: Optional[datetime] = None) -> str:
    now = now or datetime.now()
    return f"{now.strftime('%Y%m%d-%H%M')}_{slugify(', '.join(input_keywords))}.md"


def save_report(
    text: str, input_keywords: list[str], report_dir: Path, now: Optional[datetime] = None
) -> Path:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / report_filename(input_keywords, now)
    path.write_text(text, encoding="utf-8")
    return path
