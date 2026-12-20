"""베이스라인 RAG: 검색 -> 자료 번호 매기기 -> 인용 강제 프롬프트 -> 인용 검증."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .search import Hit, Searcher

NO_ANSWER = "제공된 노트에서 근거를 찾을 수 없습니다."

SYSTEM_PROMPT = f"""당신은 사용자의 개인 옵시디언 노트만을 근거로 답하는 보조자입니다.
규칙:
1. 아래 [자료]에 적힌 내용만 사용하세요. 사전 지식, 일반 상식, 추측으로 내용을 보태지 마세요.
2. 답변의 모든 문장 끝에 근거가 된 자료 번호를 [1], [2]처럼 붙이세요. 여러 자료이면 [1][3]처럼 붙이세요.
3. 자료만으로 답할 수 없으면 다른 말 없이 정확히 다음 문장만 출력하세요: {NO_ANSWER}
4. 질문의 일부만 자료로 답할 수 있으면, 답할 수 있는 부분만 답하고 나머지는 '노트에 없음'이라고 밝히세요.
5. 수치, 조건, 인과관계는 자료의 표현을 그대로 옮기세요. '크다/작다', '증가/감소' 같은 방향이나 조건을 바꾸거나, 서로 다른 자료의 내용을 섞어 하나의 주장으로 만들지 마세요.
6. 한국어로 간결하게 답하세요."""

_CITE_RE = re.compile(r"\[(\d+)\]")
_CITE_AFTER_PERIOD_RE = re.compile(r"([.!?。])\s*((?:\[\d+\]\s*)+)")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。])\s+")
_BULLET_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_MIN_CHECK_LEN = 6      # 이보다 짧은 조각("결론:" 등)은 인용 검사에서 제외


class ChatBackend(Protocol):
    model_name: str

    def chat(self, messages: list[dict]) -> str: ...


@dataclass
class RagAnswer:
    question: str
    answer: str                      # 인용 검증 표시(⚠)가 붙은 최종 답
    raw_answer: str                  # LLM 원문
    sources: list[Hit] = field(default_factory=list)
    ungrounded: list[str] = field(default_factory=list)
    refused: bool = False


def build_context(hits: list[Hit]) -> str:
    blocks = []
    for i, h in enumerate(hits, 1):
        head = f"[{i}] 노트: {h.title} | 경로: {h.note_path}"
        if h.heading:
            head += f" | 섹션: {h.heading}"
        blocks.append(f"{head}\n{h.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[Hit]) -> list[dict]:
    user = f"[자료]\n{build_context(hits)}\n\n[질문]\n{question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def _normalize_cites(line: str) -> str:
    """'문장. [1][2] 다음' -> '문장 [1][2]. 다음' (마침표 뒤에 붙은 인용을 문장 안으로 옮기고 띄어쓰기 유지)."""
    lead = line[: len(line) - len(line.lstrip())]
    body = _CITE_AFTER_PERIOD_RE.sub(lambda m: f" {m.group(2).strip()}{m.group(1)} ", line.lstrip())
    return lead + re.sub(r"[ \t]{2,}", " ", body).rstrip()


def verify_citations(answer: str, n_sources: int) -> tuple[str, list[str]]:
    """문장마다 유효한 [n] 인용이 있는지 검사. 없는 문장 뒤에 ' ⚠'를 붙이고 목록으로 돌려준다."""
    ungrounded: list[str] = []
    out_lines: list[str] = []
    for line in answer.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(NO_ANSWER):
            out_lines.append(line)
            continue
        line = _normalize_cites(line)
        parts = []
        for sent in _SENT_SPLIT_RE.split(line):
            core = _CITE_RE.sub("", _BULLET_RE.sub("", sent)).strip()
            if len(core) < _MIN_CHECK_LEN:
                parts.append(sent)
                continue
            ids = [int(x) for x in _CITE_RE.findall(sent)]
            if ids and all(1 <= i <= n_sources for i in ids):
                parts.append(sent)
            else:
                ungrounded.append(core)
                parts.append(sent.rstrip() + " ⚠")
        out_lines.append(" ".join(parts))
    return "\n".join(out_lines), ungrounded


def answer_question(
    question: str,
    searcher: Searcher,
    llm: ChatBackend,
    k: int = 6,
    max_per_note: int = 2,
    min_score: float = 0.0,
) -> RagAnswer:
    hits = searcher.search(question, k=k, max_per_note=max_per_note, min_score=min_score)
    if not hits:
        return RagAnswer(question, NO_ANSWER, NO_ANSWER, [], [], refused=True)

    raw = llm.chat(build_messages(question, hits))
    if raw.strip().startswith(NO_ANSWER):
        return RagAnswer(question, NO_ANSWER, raw, hits, [], refused=True)
    marked, ungrounded = verify_citations(raw, len(hits))
    return RagAnswer(question, marked, raw, hits, ungrounded, refused=False)
