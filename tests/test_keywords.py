import hashlib
import json

import pytest

from dtwin.cache import JsonCache
from dtwin.keywords import (
    Keyword, KeywordStore, compute_idf, extract_keywords, fallback_keywords,
)
from dtwin.models import Note


def make_note(path="a.md", title="alpha", body="본문입니다.", wikilinks=None, suffix="") -> Note:
    content = (body + suffix).encode("utf-8")
    return Note(
        path=path, title=title, body=body,
        wikilinks=wikilinks or [], content_hash=hashlib.sha256(content).hexdigest(),
    )


def kw_json(terms) -> str:
    return json.dumps({
        "keywords": [{"term": t, "gloss": f"{t}에 대한 설명", "kind": "개념"} for t in terms]
    }, ensure_ascii=False)


class ScriptedChat:
    model_name = "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, json_mode=False):
        self.calls.append((messages, json_mode))
        i = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[i]


# ---------------------------------------------------------------- 정상 파싱
def test_extract_keywords_parses_and_caches():
    note = make_note(wikilinks=["링크노트"])
    llm = ScriptedChat(kw_json(["지연", "안정성", "발열", "병렬 처리"]))
    cache = JsonCache()
    nk = extract_keywords(note, llm, cache, min_n=3)
    terms = [k.term for k in nk.keywords]
    assert {"지연", "안정성", "발열", "병렬 처리"} <= set(terms)
    assert not nk.cached
    assert all(k.source == "llm" for k in nk.keywords if k.term != "링크노트")
    assert len(llm.calls) == 1 and llm.calls[0][1] is True


def test_extract_keywords_cache_hit_zero_llm_calls():
    note = make_note(wikilinks=["링크노트"])
    llm = ScriptedChat(kw_json(["지연", "안정성", "발열"]))
    cache = JsonCache()
    extract_keywords(note, llm, cache, min_n=3)
    assert len(llm.calls) == 1
    nk2 = extract_keywords(note, llm, cache, min_n=3)
    assert nk2.cached and len(llm.calls) == 1               # 캐시 적중 -> LLM 호출 없음
    assert any(k.term == "링크노트" for k in nk2.keywords)   # 링크 보강은 캐시와 무관하게 적용


def test_dedupe_length_and_min_count_validation():
    bad = json.dumps({"keywords": [
        {"term": "지연", "gloss": "x", "kind": "속성"},
        {"term": " 지연 ", "gloss": "dup", "kind": "속성"},                 # 중복(정규화 후)
        {"term": "너무너무너무너무긴용어입니다", "gloss": "x", "kind": "개념"},  # 길이 초과
    ]})
    good = kw_json(["지연", "안정성", "발열"])
    llm = ScriptedChat(bad, good)
    nk = extract_keywords(make_note(), llm, JsonCache(), min_n=3)
    assert len(llm.calls) == 2                               # 최소 개수 미달로 재시도
    terms = [k.term for k in nk.keywords]
    assert terms.count("지연") == 1


def test_json_failure_then_retry_success():
    llm = ScriptedChat("이건 JSON이 아님", kw_json(["지연", "안정성", "발열"]))
    nk = extract_keywords(make_note(), llm, JsonCache(), min_n=3)
    assert not nk.cached and len(llm.calls) == 2
    retry_msgs = llm.calls[1][0]
    assert retry_msgs[-2]["role"] == "assistant"


def test_fallback_when_llm_always_fails_and_not_cached():
    note = make_note(body="# 첫 섹션\n내용\n## 둘째 섹션\n내용", wikilinks=["링크A", "링크B"])
    llm = ScriptedChat("쓰레기")
    cache = JsonCache()
    nk = extract_keywords(note, llm, cache, min_n=3, max_retries=1)
    assert all(k.source == "fallback" for k in nk.keywords)
    assert any(k.term == "첫 섹션" for k in nk.keywords)
    assert any(k.term == "링크A" for k in nk.keywords)
    # 폴백은 캐시되지 않음 -> 다시 호출하면 LLM을 또 부른다
    n_calls_before = len(llm.calls)
    extract_keywords(note, llm, cache, min_n=3, max_retries=1)
    assert len(llm.calls) > n_calls_before


def test_fallback_keywords_direct_no_heading_uses_title():
    note = make_note(title="제목만있는노트더길게써봄", body="헤딩 없는 본문")
    kws = fallback_keywords(note, max_links=3)
    assert kws and kws[0].source == "fallback"


# ---------------------------------------------------------------- 위키링크 보강
def test_link_keywords_limited_and_kind_link():
    note = make_note(wikilinks=["A", "B", "C", "D"])
    llm = ScriptedChat(kw_json(["지연", "안정성", "발열"]))
    nk = extract_keywords(note, llm, JsonCache(), min_n=3, max_links=2)
    link_terms = [k.term for k in nk.keywords if k.kind == "링크"]
    assert link_terms == ["A", "B"]


def test_link_keywords_skip_duplicates_with_llm_terms():
    note = make_note(wikilinks=["지연", "새링크"])
    llm = ScriptedChat(kw_json(["지연", "안정성", "발열"]))
    nk = extract_keywords(note, llm, JsonCache(), min_n=3, max_links=3)
    assert sum(1 for k in nk.keywords if k.term == "지연") == 1
    assert any(k.term == "새링크" and k.kind == "링크" for k in nk.keywords)


# ---------------------------------------------------------------- content_hash 변경 -> 재추출
def test_content_change_triggers_reextract():
    note1 = make_note(body="원래 본문입니다.")
    note2 = make_note(body="바뀐 본문입니다.")
    llm = ScriptedChat(kw_json(["지연", "안정성", "발열"]), kw_json(["새키워드1", "새키워드2", "새키워드3"]))
    cache = JsonCache()
    extract_keywords(note1, llm, cache, min_n=3)
    nk2 = extract_keywords(note2, llm, cache, min_n=3)
    assert len(llm.calls) == 2 and not nk2.cached


# ---------------------------------------------------------------- IDF
def test_compute_idf_common_term_lower_than_rare():
    data = {
        "a.md": [Keyword("공통어"), Keyword("희귀어")],
        "b.md": [Keyword("공통어")],
        "c.md": [Keyword("공통어")],
    }
    compute_idf(data)
    common_idf = data["a.md"][0].idf
    rare_idf = data["a.md"][1].idf
    assert rare_idf > common_idf >= 0.0


def test_compute_idf_term_in_every_note_near_zero():
    data = {"a.md": [Keyword("공통어")], "b.md": [Keyword("공통어")]}
    compute_idf(data)
    assert data["a.md"][0].idf == pytest.approx(0.0, abs=1e-9)


def test_compute_idf_empty_notes_noop():
    data: dict = {}
    compute_idf(data)  # 크래시하지 않음


# ---------------------------------------------------------------- KeywordStore
def test_keyword_store_ensure_progress_and_resume():
    notes = [make_note(f"n{i}.md", f"note{i}", f"본문 {i}") for i in range(3)]
    llm = ScriptedChat(kw_json(["지연", "안정성", "발열"]))
    cache = JsonCache()
    progress_calls = []
    store = KeywordStore(llm, cache, min_n=3)
    store.ensure(notes, progress=lambda d, t: progress_calls.append((d, t)))
    assert progress_calls[-1] == (3, 3)
    assert len(store) == 3
    assert len(llm.calls) == 3

    # 재실행 -> 이미 추출된 노트는 다시 호출하지 않음(이어하기)
    store.ensure(notes)
    assert len(llm.calls) == 3


def test_keyword_store_cancel_stops_early():
    notes = [make_note(f"n{i}.md", f"note{i}", f"본문 {i}") for i in range(5)]
    llm = ScriptedChat(kw_json(["지연", "안정성", "발열"]))
    store = KeywordStore(llm, JsonCache(), min_n=3)
    seen = []
    store.ensure(notes, progress=lambda d, t: seen.append(d), cancel=lambda: len(seen) >= 2)
    assert len(store) == 2


def test_keyword_store_get_and_get_or_extract():
    note = make_note()
    llm = ScriptedChat(kw_json(["지연", "안정성", "발열"]))
    store = KeywordStore(llm, JsonCache(), min_n=3)
    assert store.get(note.path) == []
    kws = store.get_or_extract(note)
    assert kws and store.get(note.path) == kws
    assert len(llm.calls) == 1
    store.get_or_extract(note)
    assert len(llm.calls) == 1                                  # 이미 추출됨 -> 다시 호출 안 함


def test_keyword_store_idf_filled_after_ensure():
    notes = [make_note("a.md", "a", "본문 a"), make_note("b.md", "b", "본문 b")]
    llm = ScriptedChat(kw_json(["지연", "안정성", "발열"]))
    store = KeywordStore(llm, JsonCache(), min_n=3)
    store.ensure(notes)
    for n in notes:
        for k in store.get(n.path):
            assert k.idf >= 0.0
