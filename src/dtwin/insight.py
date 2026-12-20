"""8단계: 핵심 키(Key) 생성 + 검증.

항해 경로의 노트들만 근거로 삼아 '어떻게 이어지는지'를 설명하는 짧은 글을 만들고,
인용/수치/의미 지지를 검증한다. rag.py와 같은 가드레일(자료만 사용, 인용 강제, NO_ANSWER)을 쓴다.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Optional

from . import rag
from .navigation import NoteSpace
from .rag import NO_ANSWER, verify_citations
from .search import Searcher
from .sieve import JSONChat, JsonCache, extract_json, make_key

INSIGHT_VERSION = 1

KEY_SYSTEM = f"""당신은 사용자의 개인 옵시디언 노트 일부(항해 경로)만 근거로 통찰을 쓰는 보조자입니다.
규칙:
1. 아래 [자료]에 적힌 내용만 사용하세요. 사전 지식, 일반 상식, 추측으로 내용을 보태지 마세요.
2. 3~6문장으로 쓰세요. 첫 문장은 전체를 한 줄로 요약한 핵심 키여야 합니다.
3. 나머지 문장은 노트들이 어떻게 이어지는지 설명하세요 — 어느 자료의 어떤 개념이 다른 자료의 어떤 개념과 연결되는지를 구체적으로 쓰세요.
4. 모든 문장 끝에 근거가 된 자료 번호를 [1], [2]처럼 붙이세요. 여러 자료이면 [1][3]처럼 붙이세요.
5. 수치, 조건, 인과관계, 방향("크다/작다", "증가/감소")은 자료의 표현을 그대로 옮기세요. 서로 다른 자료의 내용을 섞어 하나의 주장으로 만들지 마세요.
6. 자료만으로 쓸 근거가 부족하면 다른 말 없이 정확히 다음 문장만 출력하세요: {NO_ANSWER}
7. 한국어로 간결하게 쓰세요."""

VERDICT_SYSTEM = """당신은 문장이 주어진 자료 발췌로 뒷받침되는지 판정하는 검증자입니다.
[자료 발췌]와 [문장]을 보고, 문장의 주장(수치·조건·인과관계·방향 포함)이 발췌 내용과 일치하는지 판단하세요.
방향이나 조건("크다/작다", "증가/감소" 등)이 발췌와 반대이거나 발췌에 없는 내용이면 unsupported입니다.
JSON 객체 하나만 출력하세요: {"verdict": "supported|partial|unsupported", "reason": "한 문장 근거"}"""

VERDICT_RETRY = "JSON 형식이 올바르지 않습니다. 규칙대로 JSON 객체 하나만 다시 출력하세요."

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。])\s+")
_CITE_RE = re.compile(r"\[(\d+)\]")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?(?:%|[a-zA-Z]+)?")


@dataclass
class SourceRef:
    index: int
    title: str
    note_path: str
    context: str


@dataclass
class SentenceCheck:
    text: str                     # 표시용 원문(⚠/❌/? 표식 포함 가능)
    raw_text: str                 # LLM 원문 그대로의 문장
    cited: list[int] = field(default_factory=list)
    has_citation: bool = True
    numeric_mismatch: bool = False
    verdict: str = "unchecked"    # supported | partial | unsupported | unchecked
    reason: str = ""
    removed: bool = False         # strict 모드에서 제거되었는지


@dataclass
class InsightSummary:
    n_sentences: int = 0
    supported: int = 0
    partial: int = 0
    unsupported: int = 0
    unchecked: int = 0
    uncited: int = 0
    removed: int = 0


@dataclass
class InsightResult:
    text: str                      # 표시용(⚠/❌/? 표식, strict면 문제 문장 제거)
    raw_text: str                  # LLM 최종 원문
    sentences: list[SentenceCheck] = field(default_factory=list)
    summary: InsightSummary = field(default_factory=InsightSummary)
    refused: bool = False
    sources: list[SourceRef] = field(default_factory=list)


# ---------------------------------------------------------------- 발췌 생성
def build_sources(
    note_paths: list[str], searcher: Searcher, query_vec, context_chars: int = 1000
) -> list[SourceRef]:
    """경로 노트들만 대상으로, query_vec(보통 q 또는 (q+g_ref)/2)과 가까운 청크부터 발췌를 만든다.

    stage1_candidates(sieve.py)와 같은 방식(점수 높은 청크부터 context_chars까지)이지만
    전체 노트가 아니라 note_paths로 범위를 제한한다 (order=path 순서, note_paths 자체의 순서 유지).
    """
    if not searcher.chunks or not note_paths:
        return []
    scores = searcher.space_vectors @ query_vec
    by_note: dict[str, list[int]] = {}
    for i, c in enumerate(searcher.chunks):
        by_note.setdefault(c["note_path"], []).append(i)

    out: list[SourceRef] = []
    for n, path in enumerate(note_paths, 1):
        idxs = by_note.get(path)
        if not idxs:
            continue
        idxs = sorted(idxs, key=lambda i: (-scores[i], i))
        parts: list[str] = []
        total = 0
        for i in idxs:
            c = searcher.chunks[i]
            head = " > ".join(c.get("heading_path") or [])
            piece = (f"[{head}]\n" if head else "") + c["text"]
            if parts and total + len(piece) > context_chars:
                break
            parts.append(piece[:context_chars])
            total += min(len(piece), context_chars)
        first = searcher.chunks[idxs[0]]
        out.append(SourceRef(index=n, title=first["title"], note_path=path, context="\n\n".join(parts)))
    return out


# ---------------------------------------------------------------- 프롬프트
def _build_context(sources: list[SourceRef]) -> str:
    blocks = []
    for s in sources:
        blocks.append(f"[{s.index}] 노트: {s.title} | 경로: {s.note_path}\n{s.context}")
    return "\n\n".join(blocks)


def build_key_messages(
    question: str, goal: Optional[str], sources: list[SourceRef], problem_sentences: Optional[list[str]] = None
) -> list[dict]:
    user = f"[자료]\n{_build_context(sources)}\n\n[질문]\n{question}"
    if goal:
        user += f"\n[목표 조건]\n{goal}"
    if problem_sentences:
        joined = "\n".join(f"- {s}" for s in problem_sentences)
        user += (
            f"\n\n이전 답변의 다음 문장들이 자료와 맞지 않거나(근거 불일치) 수치가 달랐습니다:\n{joined}\n"
            "같은 규칙을 지키면서 문제를 고쳐 다시 쓰세요."
        )
    return [{"role": "system", "content": KEY_SYSTEM}, {"role": "user", "content": user}]


# ---------------------------------------------------------------- 검증 a: 인용 + b: 수치
def split_sentences(text: str) -> list[str]:
    """rag._SENT_SPLIT_RE/_BULLET_RE와 같은 규칙으로 문장을 쪼갠다 (검증 결과와 1:1 대응시키기 위함)."""
    out = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(NO_ANSWER):
            continue
        line2 = rag._normalize_cites(line)
        for sent in rag._SENT_SPLIT_RE.split(line2.lstrip()):
            core = rag._BULLET_RE.sub("", sent).strip()
            if len(_CITE_RE.sub("", core).strip()) >= rag._MIN_CHECK_LEN:
                out.append(sent.strip())
    return out


def _numbers_in(text: str) -> set[str]:
    return set(_NUM_RE.findall(text))


def check_sentences(raw_text: str, sources: list[SourceRef]) -> list[SentenceCheck]:
    """검증 a(인용, rag.verify_citations 재사용)와 b(수치 일치)를 문장 단위로 합친다."""
    n_sources = len(sources)
    _, ungrounded = verify_citations(raw_text, n_sources)
    ungrounded_set = set(ungrounded)

    checks: list[SentenceCheck] = []
    for sentence in split_sentences(raw_text):
        ids = [int(x) for x in _CITE_RE.findall(sentence)]
        valid_ids = [i for i in ids if 1 <= i <= n_sources]
        core = _CITE_RE.sub("", sentence).strip()
        has_citation = bool(ids) and len(valid_ids) == len(ids) and core not in ungrounded_set

        sent_nums = _numbers_in(core)
        mismatch = False
        if has_citation and sent_nums:
            cited_text = " ".join(sources[i - 1].context for i in valid_ids)
            mismatch = not sent_nums.issubset(_numbers_in(cited_text))

        checks.append(
            SentenceCheck(text=sentence, raw_text=sentence, cited=valid_ids,
                          has_citation=has_citation, numeric_mismatch=mismatch)
        )
    return checks


# ---------------------------------------------------------------- 검증 c: 의미 지지 판정
def _verdict_key(model_name: str, sentence: str, cited_text: str) -> str:
    return make_key(
        "insight_verdict", INSIGHT_VERSION, model_name, sentence,
        hashlib.sha256(cited_text.encode("utf-8")).hexdigest(),
    )


def judge_sentence(
    sentence: str, sources: list[SourceRef], llm: JSONChat, cache: JsonCache, max_retries: int = 2
) -> tuple[str, str]:
    """(verdict, reason). JSON 파싱이 끝내 실패하면 ("unchecked", "")."""
    cited_ids = [int(x) for x in _CITE_RE.findall(sentence)]
    cited_text = "\n\n".join(
        sources[i - 1].context for i in cited_ids if 1 <= i <= len(sources)
    )
    key = _verdict_key(llm.model_name, sentence, cited_text)
    hit = cache.get(key)
    if isinstance(hit, dict) and hit.get("verdict") in ("supported", "partial", "unsupported"):
        return hit["verdict"], hit.get("reason", "")

    messages = [
        {"role": "system", "content": VERDICT_SYSTEM},
        {"role": "user", "content": f"[자료 발췌]\n{cited_text}\n\n[문장]\n{sentence}"},
    ]
    for attempt in range(max_retries + 1):
        raw = llm.chat(messages, json_mode=True)
        obj = extract_json(raw)
        if isinstance(obj, dict) and obj.get("verdict") in ("supported", "partial", "unsupported"):
            verdict, reason = obj["verdict"], str(obj.get("reason", "")).strip()
            cache.set(key, {"verdict": verdict, "reason": reason})
            return verdict, reason
        if attempt < max_retries:
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": VERDICT_RETRY},
            ]
    return "unchecked", ""


# ---------------------------------------------------------------- 전체 생성 + 검증
def _run_once(
    question: str, goal: Optional[str], sources: list[SourceRef], llm: JSONChat, cache: JsonCache,
    max_retries: int, max_checked: int, problem_sentences: Optional[list[str]] = None,
) -> tuple[str, list[SentenceCheck]]:
    raw = llm.chat(build_key_messages(question, goal, sources, problem_sentences))
    if raw.strip().startswith(NO_ANSWER):
        return raw, []
    checks = check_sentences(raw, sources)
    for c in checks[:max_checked]:
        if c.has_citation:
            c.verdict, c.reason = judge_sentence(c.raw_text, sources, llm, cache, max_retries)
    return raw, checks


def _n_problems(checks: list[SentenceCheck]) -> int:
    """재생성 채택 기준: unsupported + numeric_mismatch만 합산(인용 없음은 제외)."""
    return sum(1 for c in checks if c.verdict == "unsupported" or c.numeric_mismatch)


def _render(checks: list[SentenceCheck], strict: bool) -> tuple[str, InsightSummary]:
    summary = InsightSummary(n_sentences=len(checks))
    lines = []
    for c in checks:
        if not c.has_citation:
            summary.uncited += 1
        if c.verdict == "supported":
            summary.supported += 1
        elif c.verdict == "partial":
            summary.partial += 1
        elif c.verdict == "unsupported":
            summary.unsupported += 1
        else:
            summary.unchecked += 1

        problem = (not c.has_citation) or c.numeric_mismatch or c.verdict == "unsupported"
        if strict and problem:
            c.removed = True
            summary.removed += 1
            continue
        mark = ""
        if not c.has_citation:
            mark = " ⚠"
        elif c.numeric_mismatch or c.verdict == "unsupported":
            mark = " ❌"
        elif c.verdict == "unchecked":
            mark = " ?"
        c.text = c.raw_text + mark
        lines.append(c.text)
    return " ".join(lines), summary


def generate_insight(
    question: str,
    sources: list[SourceRef],
    llm: JSONChat,
    cache: Optional[JsonCache] = None,
    goal: Optional[str] = None,
    max_retries: int = 2,
    max_checked: int = 8,
    max_regens: int = 1,
    strict: bool = False,
) -> InsightResult:
    """핵심 키를 생성하고 3종 검증 후 strict 여부에 따라 렌더링한다."""
    cache = cache or JsonCache()
    if not sources:
        return InsightResult(text="", raw_text="", refused=True, sources=[])

    raw, checks = _run_once(question, goal, sources, llm, cache, max_retries, max_checked)
    if not checks and raw.strip().startswith(NO_ANSWER):
        return InsightResult(text=NO_ANSWER, raw_text=raw, refused=True, sources=sources)

    best_raw, best_checks = raw, checks
    best_n = _n_problems(checks)
    for _ in range(max_regens):
        if best_n == 0:
            break
        problems = [c.raw_text for c in best_checks if c.verdict == "unsupported" or c.numeric_mismatch]
        raw2, checks2 = _run_once(
            question, goal, sources, llm, cache, max_retries, max_checked, problem_sentences=problems
        )
        if not checks2 and raw2.strip().startswith(NO_ANSWER):
            continue
        n2 = _n_problems(checks2)
        if n2 < best_n:
            best_raw, best_checks, best_n = raw2, checks2, n2

    text, summary = _render(best_checks, strict)
    return InsightResult(text=text, raw_text=best_raw, sentences=best_checks, summary=summary,
                          refused=False, sources=sources)
