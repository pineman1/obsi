"""5단계: 2단계 깔때기 (Sieve).

1차  질문 -> LLM이 '핵심 지표' 1개(와 세부 지표 3~5개)를 정한다.
     핵심 지표를 반영한 질문으로 전체 노트 중 상위 N개(기본 50)를 고른다.
2차  후보 노트마다 LLM이 세부 지표별로 0~10점을 JSON으로 채점한다.

- 모든 LLM 호출은 JSON 모드 + temperature 0 + seed 고정.
- JSON이 깨지거나 지표가 빠지면 교정 메시지를 붙여 재시도하고, 끝내 실패하면 해당 노트를 'failed'로 표시한다.
- 결과는 디스크 캐시(jsonl)에 저장되어 같은 질문/노트/지표/발췌는 다시 호출하지 않는다.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Protocol

from .search import Searcher

CRITERIA_VERSION = 1
SCORE_VERSION = 1
MIN_METRICS, MAX_METRICS = 2, 6
SCORE_MIN, SCORE_MAX = 0.0, 10.0

CRITERIA_SYSTEM = """당신은 질문을 분석하는 도우미입니다.
사용자의 질문에 좋은 답을 하려면 개인 노트를 어떤 기준으로 평가해야 하는지 정하세요.
JSON 객체 하나만 출력하세요. 형식:
{"core_metric": {"name": "...", "description": "..."}, "metrics": [{"name": "...", "description": "..."}]}
규칙:
1. metrics는 3~5개. name은 2~8자의 짧은 명사구이고 서로 겹치지 않아야 합니다.
2. core_metric은 질문이 가장 중요하게 요구하는 지표 1개이며, metrics 안의 name 중 하나와 같아야 합니다.
3. description은 '이 지표가 높다'는 것이 무슨 뜻인지 한 문장으로 설명합니다.
4. 질문이 사실을 묻는다면 '정확성', '구체성'처럼 내용의 질을 보는 지표를, 아이디어나 판단을 묻는다면 '실현 가능성', '독창성'처럼 평가 지표를 고르세요.
예시 질문: 소규모 팀이 지금 시작하기 좋은 사업 아이디어는?
예시 출력: {"core_metric": {"name": "실현 가능성", "description": "적은 인력과 자본으로 바로 시작할 수 있는 정도"}, "metrics": [{"name": "경제성", "description": "초기 비용 대비 수익 가능성이 높은 정도"}, {"name": "실현 가능성", "description": "적은 인력과 자본으로 바로 시작할 수 있는 정도"}, {"name": "독창성", "description": "기존 서비스와 구별되는 정도"}]}"""

SCORE_SYSTEM = """당신은 노트 평가자입니다. 사용자의 질문, 평가 지표, 노트 발췌가 주어집니다.
[노트 발췌]만 읽고, 각 지표에 대해 이 노트가 질문에 답하는 데 얼마나 기여하는지 0~10 정수로 채점하세요.
규칙:
1. 발췌에 근거가 없는 지표는 0점입니다. 추측하거나 일반 상식으로 점수를 주지 마세요.
2. 기준: 0=관련 정보 없음, 3=약하게 관련, 5=부분적으로 도움, 8=직접 도움, 10=핵심 근거.
3. JSON 객체 하나만 출력하세요: {"scores": {"지표명": 정수, ...}, "reason": "한 문장 근거"}
4. 지표명은 주어진 이름을 그대로 사용하고 모든 지표를 빠짐없이 채점하세요."""

CRITERIA_RETRY = "JSON 형식이 올바르지 않거나 필수 항목이 부족합니다. 규칙대로 JSON 객체 하나만 다시 출력하세요."
SCORE_RETRY = "JSON 형식이 올바르지 않거나 지표가 빠졌습니다. 지표명을 그대로 사용해 모든 지표의 점수를 담은 JSON만 다시 출력하세요."


class JSONChat(Protocol):
    model_name: str

    def chat(self, messages: list[dict], json_mode: bool = False) -> str: ...


# ---------------------------------------------------------------- 데이터
@dataclass
class Criterion:
    name: str
    description: str = ""


@dataclass
class Criteria:
    core: Criterion
    metrics: list[Criterion]
    from_fallback: bool = False

    def signature(self) -> list[str]:
        return [m.name for m in self.metrics]


@dataclass
class Candidate:
    note_path: str
    title: str
    top_folder: Optional[str]
    slot_folder: Optional[str]
    stage1_score: float
    chunk_ids: list[str]
    context: str


@dataclass
class ScoredNote:
    candidate: Candidate
    scores: dict[str, Optional[float]]
    reason: str = ""
    cached: bool = False

    @property
    def valid_scores(self) -> list[float]:
        return [v for v in self.scores.values() if v is not None]

    @property
    def composite(self) -> Optional[float]:
        v = self.valid_scores
        return sum(v) / len(v) if v else None

    @property
    def failed(self) -> bool:
        return not self.valid_scores

    @property
    def incomplete(self) -> bool:
        return not self.failed and len(self.valid_scores) < len(self.scores)


@dataclass
class SieveResult:
    question: str
    criteria: Criteria
    n_notes_total: int
    candidates: list[Candidate]
    scored: list[ScoredNote]
    cache_hits: int = 0

    @property
    def n_failed(self) -> int:
        return sum(1 for s in self.scored if s.failed)

    @property
    def n_incomplete(self) -> int:
        return sum(1 for s in self.scored if s.incomplete)


# ---------------------------------------------------------------- 캐시
class JsonCache:
    """append-only jsonl 캐시. path=None이면 메모리에만 둔다(디스크 기록 없음)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self._data: dict[str, object] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self._data[rec["k"]] = rec["v"]
                except (ValueError, KeyError, TypeError):
                    continue            # 중간에 끊긴 줄은 무시

    def get(self, key: str):
        return self._data.get(key)

    def set(self, key: str, value) -> None:
        self._data[key] = value
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")


def make_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- JSON 파싱
def extract_json(text: str) -> Optional[dict]:
    """코드펜스나 앞뒤 잡담이 붙어도 첫 번째 JSON 객체를 꺼낸다. 실패하면 None."""
    t = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.I)
    t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except ValueError:
                        pass
                    break
        start = t.find("{", start + 1)
    return None


def _norm(s) -> str:
    return re.sub(r"\s+", "", str(s)).lower()


# ---------------------------------------------------------------- 지표 추출
def _to_criterion(x) -> Optional[Criterion]:
    if isinstance(x, str):
        x = {"name": x}
    if not isinstance(x, dict):
        return None
    name = str(x.get("name", "")).strip()[:30]
    if not name:
        return None
    return Criterion(name=name, description=str(x.get("description", "")).strip())


def _parse_criteria(obj: Optional[dict]) -> Optional[Criteria]:
    if not obj or not isinstance(obj.get("metrics"), list):
        return None
    metrics: list[Criterion] = []
    seen: set[str] = set()
    for m in obj["metrics"]:
        c = _to_criterion(m)
        if c and _norm(c.name) not in seen:
            metrics.append(c)
            seen.add(_norm(c.name))
    if len(metrics) < MIN_METRICS:
        return None
    core = _to_criterion(obj.get("core_metric"))
    if core is None:
        core = metrics[0]
    else:
        match = next((m for m in metrics if _norm(m.name) == _norm(core.name)), None)
        if match is not None:
            core = match
        else:                                   # core가 metrics에 없으면 맨 앞에 넣는다
            metrics = [core] + metrics
    return Criteria(core=core, metrics=metrics[:MAX_METRICS])


def fallback_criteria() -> Criteria:
    metrics = [
        Criterion("관련성", "질문에 직접 답하는 데 필요한 내용을 담고 있는 정도"),
        Criterion("구체성", "구체적인 사실, 수치, 예시를 담고 있는 정도"),
        Criterion("활용 가능성", "질문의 목적에 바로 쓸 수 있는 정도"),
    ]
    return Criteria(core=metrics[0], metrics=metrics, from_fallback=True)


def _criteria_to_dict(c: Criteria) -> dict:
    return {
        "core": {"name": c.core.name, "description": c.core.description},
        "metrics": [{"name": m.name, "description": m.description} for m in c.metrics],
    }


def _criteria_from_dict(d: dict) -> Criteria:
    metrics = [Criterion(m["name"], m.get("description", "")) for m in d["metrics"]]
    core = next((m for m in metrics if m.name == d["core"]["name"]), metrics[0])
    return Criteria(core=core, metrics=metrics)


def extract_criteria(
    question: str, llm: JSONChat, cache: JsonCache, max_retries: int = 2
) -> tuple[Criteria, bool]:
    """(지표, 캐시 적중 여부). 끝내 실패하면 일반 지표(fallback)를 쓴다."""
    key = make_key("criteria", CRITERIA_VERSION, llm.model_name, question)
    hit = cache.get(key)
    if hit is not None:
        try:
            return _criteria_from_dict(hit), True
        except (KeyError, TypeError, IndexError):
            pass
    messages = [
        {"role": "system", "content": CRITERIA_SYSTEM},
        {"role": "user", "content": f"[질문]\n{question}"},
    ]
    for attempt in range(max_retries + 1):
        raw = llm.chat(messages, json_mode=True)
        parsed = _parse_criteria(extract_json(raw))
        if parsed is not None:
            cache.set(key, _criteria_to_dict(parsed))
            return parsed, False
        if attempt < max_retries:
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": CRITERIA_RETRY},
            ]
    return fallback_criteria(), False


# ---------------------------------------------------------------- 1차 필터
def stage1_candidates(
    query_text: str, searcher: Searcher, n: int = 50, context_chars: int = 1500
) -> list[Candidate]:
    """노트 단위 상위 n개. 노트 점수 = 그 노트 청크 점수의 최댓값. 발췌 = 점수 높은 청크부터 context_chars까지."""
    if not searcher.chunks or n <= 0:
        return []
    scores = searcher.score_all(query_text)
    by_note: dict[str, list[int]] = {}
    for i, c in enumerate(searcher.chunks):
        by_note.setdefault(c["note_path"], []).append(i)

    ranked = sorted(
        ((float(max(scores[i] for i in idxs)), path) for path, idxs in by_note.items()),
        key=lambda x: (-x[0], x[1]),
    )[:n]

    out: list[Candidate] = []
    for best, path in ranked:
        idxs = sorted(by_note[path], key=lambda i: (-scores[i], i))
        parts: list[str] = []
        ids: list[str] = []
        total = 0
        for i in idxs:
            c = searcher.chunks[i]
            head = " > ".join(c.get("heading_path") or [])
            piece = (f"[{head}]\n" if head else "") + c["text"]
            if parts and total + len(piece) > context_chars:
                break
            parts.append(piece[:context_chars])
            ids.append(c["chunk_id"])
            total += min(len(piece), context_chars)
        first = searcher.chunks[idxs[0]]
        out.append(
            Candidate(
                note_path=path,
                title=first["title"],
                top_folder=first.get("top_folder"),
                slot_folder=first.get("slot_folder"),
                stage1_score=best,
                chunk_ids=ids,
                context="\n\n".join(parts),
            )
        )
    return out


# ---------------------------------------------------------------- 2차 채점
def _score_messages(question: str, criteria: Criteria, cand: Candidate) -> list[dict]:
    metric_lines = "\n".join(
        f"- {m.name}: {m.description}" if m.description else f"- {m.name}" for m in criteria.metrics
    )
    user = (
        f"[질문]\n{question}\n\n[평가 지표]\n{metric_lines}\n\n"
        f"[노트 발췌]\n제목: {cand.title}\n{cand.context}"
    )
    return [{"role": "system", "content": SCORE_SYSTEM}, {"role": "user", "content": user}]


def _to_score(v) -> Optional[float]:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        x = float(v)
    elif isinstance(v, str):
        m = re.search(r"-?\d+(?:\.\d+)?", v)
        if not m:
            return None
        x = float(m.group())
    else:
        return None
    if x != x:                                  # NaN
        return None
    return min(SCORE_MAX, max(SCORE_MIN, x))


def _parse_scores(obj: dict, metrics: list[Criterion]) -> tuple[dict[str, Optional[float]], str]:
    inner = obj.get("scores")
    src = inner if isinstance(inner, dict) else obj      # 최상위에 지표가 바로 있어도 허용
    lookup = {_norm(k): v for k, v in src.items()}
    scores = {m.name: _to_score(lookup.get(_norm(m.name))) for m in metrics}
    return scores, str(obj.get("reason", "")).strip()


def score_note(
    question: str,
    criteria: Criteria,
    cand: Candidate,
    llm: JSONChat,
    cache: JsonCache,
    max_retries: int = 2,
) -> ScoredNote:
    key = make_key(
        "score", SCORE_VERSION, llm.model_name, question, criteria.signature(),
        cand.note_path, hashlib.sha256(cand.context.encode("utf-8")).hexdigest(),
    )
    hit = cache.get(key)
    if isinstance(hit, dict) and isinstance(hit.get("scores"), dict):
        return ScoredNote(cand, hit["scores"], hit.get("reason", ""), cached=True)

    messages = _score_messages(question, criteria, cand)
    best: Optional[tuple[dict[str, Optional[float]], str]] = None
    for attempt in range(max_retries + 1):
        raw = llm.chat(messages, json_mode=True)
        obj = extract_json(raw)
        if obj is not None:
            scores, reason = _parse_scores(obj, criteria.metrics)
            n_ok = sum(v is not None for v in scores.values())
            if best is None or n_ok > sum(v is not None for v in best[0].values()):
                best = (scores, reason)
            if n_ok == len(scores):
                break
        if attempt < max_retries:
            messages = messages + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": SCORE_RETRY},
            ]

    if best is None:
        return ScoredNote(cand, {m.name: None for m in criteria.metrics}, "")
    scored = ScoredNote(cand, best[0], best[1])
    if not scored.failed and not scored.incomplete:   # 완전한 결과만 캐시
        cache.set(key, {"scores": scored.scores, "reason": scored.reason})
    return scored


def sort_scored(items: list[ScoredNote]) -> list[ScoredNote]:
    return sorted(
        items,
        key=lambda s: (s.failed, -(s.composite or 0.0), -s.candidate.stage1_score, s.candidate.note_path),
    )


def score_candidates(
    question: str,
    criteria: Criteria,
    candidates: list[Candidate],
    llm: JSONChat,
    cache: JsonCache,
    max_retries: int = 2,
    progress: Optional[Callable[[int, int], None]] = None,
) -> list[ScoredNote]:
    out: list[ScoredNote] = []
    for i, cand in enumerate(candidates, 1):
        out.append(score_note(question, criteria, cand, llm, cache, max_retries))
        if progress:
            progress(i, len(candidates))
    return sort_scored(out)


# ---------------------------------------------------------------- 전체 실행
def run_sieve(
    question: str,
    searcher: Searcher,
    llm: JSONChat,
    cache: JsonCache,
    n: int = 50,
    context_chars: int = 1500,
    max_retries: int = 2,
    progress: Optional[Callable[[int, int], None]] = None,
) -> SieveResult:
    criteria, crit_cached = extract_criteria(question, llm, cache, max_retries)
    query_text = f"{question}\n핵심 지표: {criteria.core.name}"
    if criteria.core.description:
        query_text += f" - {criteria.core.description}"
    candidates = stage1_candidates(query_text, searcher, n, context_chars)
    scored = score_candidates(question, criteria, candidates, llm, cache, max_retries, progress)
    n_notes = len({c["note_path"] for c in searcher.chunks})
    hits = sum(1 for s in scored if s.cached) + (1 if crit_cached else 0)
    return SieveResult(question, criteria, n_notes, candidates, scored, hits)
