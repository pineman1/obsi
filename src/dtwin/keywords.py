"""재작성 2/5: 노트 키워드 추출과 캐시.

연상 탐색에서 노트와 노트를 잇는 "다리"는 노트의 키워드다. 흔한 주제어("제어", "모델")가 아니라
노트 본문에 실제 근거가 있는 구체적인 개념/속성/관계를 LLM으로 뽑는다.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

from .cache import JsonCache, make_key
from .chunker import clean_text
from .jsonutil import JSONChat, chat_json
from .models import Note

KEYWORDS_VERSION = 1
MAX_TERM_LEN = 12
MAX_GLOSS_LEN = 40
KINDS = ("개념", "속성", "링크")

SYSTEM_PROMPT = """당신은 개인 노트에서 다른 노트와 연결될 수 있는 키워드를 뽑는 도우미입니다.
이 노트에서 다른 노트와 연결될 수 있는 구체적인 개념/속성/관계를 5~8개 뽑으세요.
규칙:
1. "제어", "모델", "시스템", "데이터"처럼 어디에나 쓰이는 흔한 일반어는 피하세요.
2. 노트 본문에 실제로 등장하거나 근거가 있는 것만 쓰세요. 추측하지 마세요.
3. term은 2~12자의 짧은 명사(구)이고 서로 겹치지 않아야 합니다.
4. gloss는 이 노트 내용에 근거한 한 줄 설명이며 40자 이내입니다.
5. kind는 "개념"(원리/이론/방법 등) 또는 "속성"(지연, 안정성, 발열, 병렬 처리 같은 구체적 특성) 중 하나입니다.
6. JSON 객체 하나만 출력하세요: {"keywords": [{"term": "...", "gloss": "...", "kind": "개념|속성"}, ...]}
예시: {"keywords": [{"term": "지연", "gloss": "요청과 응답 사이의 시간 간격이 발생함", "kind": "속성"},
{"term": "병렬 처리", "gloss": "여러 작업을 동시에 수행해 속도를 높임", "kind": "개념"}]}"""

RETRY_MESSAGE = "JSON 형식이 올바르지 않거나 키워드가 너무 적습니다. 규칙대로 JSON 객체 하나만, 흔한 일반어를 피해 다시 출력하세요."


@dataclass
class Keyword:
    term: str
    gloss: str = ""
    kind: str = "개념"                    # "개념" | "속성" | "링크"
    idf: float = 0.0
    source: str = "llm"                  # "llm" | "link" | "fallback"


@dataclass
class NoteKeywords:
    note_path: str
    keywords: list[Keyword] = field(default_factory=list)
    cached: bool = False


# ---------------------------------------------------------------- 정규화/검증
def _norm_term(s: str) -> str:
    return re.sub(r"\s+", "", str(s)).lower()


def _clean_term(x) -> Optional[str]:
    s = str(x).strip()
    s = re.sub(r"\s+", " ", s)
    if not s or len(s) > MAX_TERM_LEN:
        return None
    return s


def _clean_gloss(x) -> str:
    return str(x or "").strip()[:MAX_GLOSS_LEN]


def _clean_kind(x) -> str:
    s = str(x or "").strip()
    return s if s in KINDS else "개념"


def _parse_keywords(obj: Optional[dict], min_n: int) -> Optional[list[Keyword]]:
    if not obj or not isinstance(obj.get("keywords"), list):
        return None
    out: list[Keyword] = []
    seen: set[str] = set()
    for item in obj["keywords"]:
        if not isinstance(item, dict):
            continue
        term = _clean_term(item.get("term", ""))
        if term is None:
            continue
        key = _norm_term(term)
        if key in seen:
            continue
        seen.add(key)
        out.append(
            Keyword(
                term=term, gloss=_clean_gloss(item.get("gloss")),
                kind=_clean_kind(item.get("kind")), source="llm",
            )
        )
    if len(out) < min_n:
        return None
    return out


# ---------------------------------------------------------------- 캐시 (직렬화)
def _keywords_to_dict(kws: list[Keyword]) -> dict:
    return {"keywords": [{"term": k.term, "gloss": k.gloss, "kind": k.kind} for k in kws]}


def _keywords_from_dict(d: dict) -> list[Keyword]:
    return [
        Keyword(term=k["term"], gloss=k.get("gloss", ""), kind=k.get("kind", "개념"), source="llm")
        for k in d.get("keywords", [])
    ]


def _cache_key(llm_model: str, note: Note) -> str:
    return make_key("keywords", KEYWORDS_VERSION, llm_model, note.content_hash)


# ---------------------------------------------------------------- 위키링크 보강
def _link_keywords(note: Note, max_links: int, existing: set[str]) -> list[Keyword]:
    out: list[Keyword] = []
    for target in note.wikilinks:
        if len(out) >= max_links:
            break
        term = _clean_term(target)
        if term is None:
            continue
        key = _norm_term(term)
        if key in existing or key in {_norm_term(o.term) for o in out}:
            continue
        out.append(Keyword(term=term, gloss=target.strip(), kind="링크", source="link"))
    return out


def _augment_with_links(kws: list[Keyword], note: Note, max_links: int) -> list[Keyword]:
    existing = {_norm_term(k.term) for k in kws}
    links = _link_keywords(note, max_links, existing)
    return list(kws) + links


_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$", re.MULTILINE)


# ---------------------------------------------------------------- 폴백
def fallback_keywords(note: Note, max_links: int) -> list[Keyword]:
    """LLM이 끝내 실패하면 헤딩 경로와 위키링크로 키워드를 만든다. 캐시하지 않는다."""
    out: list[Keyword] = []
    seen: set[str] = set()
    body = clean_text(note.body)
    for m in _HEADING_RE.finditer(body):
        term = _clean_term(m.group(2))
        if term is None:
            continue
        key = _norm_term(term)
        if key in seen:
            continue
        seen.add(key)
        out.append(Keyword(term=term, gloss=f"{note.title}의 헤딩", kind="개념", source="fallback"))
    for kw in _link_keywords(note, max_links, seen):
        kw.source = "fallback"
        out.append(kw)
    if not out:
        out.append(Keyword(term=note.title[:MAX_TERM_LEN], gloss="노트 제목", kind="개념", source="fallback"))
    return out


# ---------------------------------------------------------------- 추출
def extract_keywords(
    note: Note,
    llm: JSONChat,
    cache: JsonCache,
    context_chars: int = 3000,
    min_n: int = 3,
    max_n: int = 8,
    max_links: int = 3,
    max_retries: int = 2,
) -> NoteKeywords:
    """노트 하나의 키워드를 뽑는다. 완전한 LLM 결과만 캐시한다."""
    key = _cache_key(llm.model_name, note)
    hit = cache.get(key)
    if isinstance(hit, dict):
        try:
            kws = _augment_with_links(_keywords_from_dict(hit), note, max_links)
            return NoteKeywords(note.path, kws, cached=True)
        except (KeyError, TypeError):
            pass

    body = clean_text(note.body)[:context_chars]
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"[노트 제목]\n{note.title}\n\n[노트 본문]\n{body}"},
    ]
    parsed, _raw, _n_calls = chat_json(
        llm, messages, lambda obj: _parse_keywords(obj, min_n), RETRY_MESSAGE, max_retries=max_retries,
    )
    if parsed is not None:
        parsed = parsed[:max_n]
        cache.set(key, _keywords_to_dict(parsed))
        return NoteKeywords(note.path, _augment_with_links(parsed, note, max_links), cached=False)

    # 폴백: 캐시하지 않는다
    return NoteKeywords(note.path, fallback_keywords(note, max_links), cached=False)


# ---------------------------------------------------------------- IDF
def compute_idf(all_keywords: dict[str, list[Keyword]]) -> None:
    """정규화한 term의 문서 빈도(df)로 idf를 계산해 각 Keyword.idf를 제자리에서 채운다.

    idf = log((N+1)/(df+1)) / log(N+1).  N = 노트 수. 많은 노트에 흔한 키워드일수록 idf가 낮다(0에 가까움).
    모든 노트에 있는 키워드는 idf가 0에 가깝고, 노트 하나에만 있는 키워드는 idf가 1에 가깝다.
    """
    n = len(all_keywords)
    if n == 0:
        return
    df: dict[str, int] = {}
    for kws in all_keywords.values():
        for term in {_norm_term(k.term) for k in kws}:
            df[term] = df.get(term, 0) + 1
    denom = math.log(n + 1)
    for kws in all_keywords.values():
        for k in kws:
            d = df.get(_norm_term(k.term), 0)
            k.idf = (math.log((n + 1) / (d + 1)) / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------- 저장소
class KeywordStore:
    """볼트의 모든 노트에 대해 키워드를 보관한다."""

    def __init__(
        self,
        llm: JSONChat,
        cache: JsonCache,
        context_chars: int = 3000,
        min_n: int = 3,
        max_n: int = 8,
        max_links: int = 3,
        max_retries: int = 2,
    ) -> None:
        self.llm = llm
        self.cache = cache
        self.context_chars = context_chars
        self.min_n = min_n
        self.max_n = max_n
        self.max_links = max_links
        self.max_retries = max_retries
        self._by_path: dict[str, list[Keyword]] = {}
        self._idf_dirty = True

    def _extract(self, note: Note) -> NoteKeywords:
        return extract_keywords(
            note, self.llm, self.cache, self.context_chars, self.min_n, self.max_n,
            self.max_links, self.max_retries,
        )

    def ensure(
        self,
        notes: list[Note],
        progress: Optional[Callable[[int, int], None]] = None,
        cancel: Optional[Callable[[], bool]] = None,
    ) -> None:
        """캐시에 없는 노트만 추출한다(진행 콜백/취소 지원). 폴백 결과는 캐시되지 않으므로 다음 실행에서 다시 시도된다."""
        total = len(notes)
        for i, note in enumerate(notes, 1):
            if cancel and cancel():
                break
            if note.path not in self._by_path:
                nk = self._extract(note)
                self._by_path[note.path] = nk.keywords
                self._idf_dirty = True
            if progress:
                progress(i, total)
        self._recompute_idf_if_needed()

    def _recompute_idf_if_needed(self) -> None:
        if self._idf_dirty and self._by_path:
            compute_idf(self._by_path)
            self._idf_dirty = False

    def get(self, note_path: str) -> list[Keyword]:
        """idf가 채워진 키워드 목록. 추출이 안 된 노트는 빈 목록."""
        self._recompute_idf_if_needed()
        return self._by_path.get(note_path, [])

    def get_or_extract(self, note: Note) -> list[Keyword]:
        """추출이 안 된 노트는 즉석에서 추출한다(지연 추출)."""
        if note.path not in self._by_path:
            nk = self._extract(note)
            self._by_path[note.path] = nk.keywords
            self._idf_dirty = True
        self._recompute_idf_if_needed()
        return self._by_path[note.path]

    def __len__(self) -> int:
        return len(self._by_path)
