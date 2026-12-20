import json
from pathlib import Path

import pytest

from dtwin.chunker import ChunkParams
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.index import build_index
from dtwin.search import Searcher
from dtwin.sieve import (
    Candidate, Criteria, Criterion, JsonCache, ScoredNote, extract_criteria, extract_json,
    make_key, run_sieve, score_candidates, score_note, sort_scored, stage1_candidates,
)
from dtwin.vault import load_vault

P = ChunkParams(max_chars=300, min_chars=40, overlap=30)
CRITERIA_JSON = json.dumps({
    "core_metric": {"name": "실현 가능성", "description": "바로 해볼 수 있는 정도"},
    "metrics": [
        {"name": "경제성", "description": "비용 대비 효과"},
        {"name": "실현 가능성", "description": "바로 해볼 수 있는 정도"},
        {"name": "독창성", "description": "새로운 정도"},
    ],
}, ensure_ascii=False)


class ScriptedChat:
    """미리 정해진 응답을 순서대로 돌려준다. 마지막 응답은 반복."""
    model_name = "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, json_mode=False):
        self.calls.append((messages, json_mode))
        i = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[i]


class RouterChat:
    """질문 분석/채점 호출을 구분해서 답한다. 'alpha' 노트에는 높은 점수."""
    model_name = "fake-router"

    def __init__(self):
        self.calls = []

    def chat(self, messages, json_mode=False):
        self.calls.append(messages)
        if "질문을 분석" in messages[0]["content"]:
            return CRITERIA_JSON
        high = "제목: alpha" in messages[1]["content"]
        s = 9 if high else 2
        return json.dumps({"scores": {"경제성": s, "실현 가능성": s, "독창성": s}, "reason": "테스트"})


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def searcher(tmp_path):
    v = tmp_path / "vault"
    for name in ("alpha", "beta", "gamma", "delta"):
        write(v, f"10. G/11 A/{name}.md", f"# {name}\n" + f"{name} 노트의 고유한 내용입니다. " * 25)
    notes = load_vault(Config(vault_path=v, exclude_folders=[])).notes
    emb = HashEmbedder()
    build_index(notes, emb, P, tmp_path / "idx")
    return Searcher(tmp_path / "idx", emb)


CRIT = Criteria(
    core=Criterion("실현 가능성"),
    metrics=[Criterion("경제성"), Criterion("실현 가능성"), Criterion("독창성")],
)


def cand(title="alpha", ctx="발췌 내용", s1=0.5):
    return Candidate(f"10. G/{title}.md", title, "10", "11", s1, [f"{title}#0"], ctx)


# ---------------------------------------------------------------- extract_json
def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('설명입니다. {"a": {"b": 2}} 끝') == {"a": {"b": 2}}
    assert extract_json('{"a": "중괄호 } 포함"}') == {"a": "중괄호 } 포함"}
    assert extract_json('앞 {깨진 json 뒤 {"ok": true}') == {"ok": True}
    assert extract_json("JSON 없음") is None
    assert extract_json("[1, 2]") is None


# ---------------------------------------------------------------- 지표 추출
def test_extract_criteria_ok_and_cached():
    cache, llm = JsonCache(), ScriptedChat(CRITERIA_JSON)
    c, hit = extract_criteria("질문", llm, cache)
    assert not hit and not c.from_fallback
    assert c.core.name == "실현 가능성" and [m.name for m in c.metrics] == ["경제성", "실현 가능성", "독창성"]
    assert c.core is c.metrics[1]
    assert llm.calls[0][1] is True                      # JSON 모드로 호출
    c2, hit2 = extract_criteria("질문", llm, cache)
    assert hit2 and len(llm.calls) == 1 and c2.signature() == c.signature()


def test_extract_criteria_retry_then_success():
    llm = ScriptedChat("이건 JSON이 아님", CRITERIA_JSON)
    c, _ = extract_criteria("질문", llm, JsonCache())
    assert not c.from_fallback and len(llm.calls) == 2
    retry_msgs = llm.calls[1][0]
    assert retry_msgs[-2]["role"] == "assistant" and "JSON" in retry_msgs[-1]["content"]


def test_extract_criteria_fallback_when_always_invalid():
    c, _ = extract_criteria("질문", ScriptedChat("쓰레기"), JsonCache(), max_retries=1)
    assert c.from_fallback and c.core.name == "관련성" and len(c.metrics) == 3


def test_criteria_core_not_in_metrics_and_dedupe_and_cap():
    obj = {"core_metric": {"name": "새 지표"},
           "metrics": [{"name": "A"}, {"name": " a "}, {"name": "B"}, {"name": "C"},
                       {"name": "D"}, {"name": "E"}, {"name": "F"}, {"name": "G"}]}
    c, _ = extract_criteria("q", ScriptedChat(json.dumps(obj)), JsonCache())
    names = [m.name for m in c.metrics]
    assert names[0] == "새 지표" and len(names) == 6 and names.count("A") == 1
    assert c.core.name == "새 지표"


def test_criteria_too_few_metrics_falls_back():
    obj = {"core_metric": {"name": "A"}, "metrics": [{"name": "A"}]}
    c, _ = extract_criteria("q", ScriptedChat(json.dumps(obj)), JsonCache(), max_retries=0)
    assert c.from_fallback


# ---------------------------------------------------------------- 1차 필터
def test_stage1_ranks_matching_note_first(searcher):
    target = next(c for c in searcher.chunks if c["title"] == "gamma")
    out = stage1_candidates(target["embed_text"], searcher, n=3, context_chars=500)
    assert len(out) == 3 and out[0].title == "gamma"
    assert out[0].stage1_score == pytest.approx(1.0, abs=1e-5)
    assert [c.stage1_score for c in out] == sorted((c.stage1_score for c in out), reverse=True)
    assert len({c.note_path for c in out}) == 3                     # 노트 단위로 중복 없음
    assert out[0].top_folder == "10" and out[0].slot_folder == "11"


def test_stage1_context_limit_and_chunk_ids(searcher):
    out = stage1_candidates("아무 질문", searcher, n=10, context_chars=400)
    assert len(out) == 4                                            # n보다 노트가 적으면 전부
    for c in out:
        assert 0 < len(c.context) <= 400 + 60                       # 발췌 길이 제한 (구분자 여유)
        assert c.chunk_ids and all(i.startswith(c.note_path) for i in c.chunk_ids)


def test_stage1_empty_cases(searcher):
    assert stage1_candidates("q", searcher, n=0) == []


# ---------------------------------------------------------------- 채점
def test_score_note_parses_and_clamps():
    reply = json.dumps({"scores": {"경제성": 15, "실현 가능성": "7", "독창성": -3}, "reason": "근거"})
    s = score_note("q", CRIT, cand(), ScriptedChat(reply), JsonCache())
    assert s.scores == {"경제성": 10.0, "실현 가능성": 7.0, "독창성": 0.0}
    assert s.composite == pytest.approx(17 / 3) and s.reason == "근거"
    assert not s.failed and not s.incomplete and not s.cached


def test_score_note_accepts_flat_json_and_spacing_in_names():
    reply = json.dumps({"경제성": 3, "실현가능성": 4, "독창성": 5})
    s = score_note("q", CRIT, cand(), ScriptedChat(reply), JsonCache())
    assert s.scores["실현 가능성"] == 4.0 and not s.incomplete


def test_score_note_retries_on_missing_metric():
    bad = json.dumps({"scores": {"경제성": 5}})
    good = json.dumps({"scores": {"경제성": 5, "실현 가능성": 6, "독창성": 7}})
    llm = ScriptedChat(bad, good)
    s = score_note("q", CRIT, cand(), llm, JsonCache())
    assert len(llm.calls) == 2 and not s.incomplete and s.scores["독창성"] == 7.0
    assert llm.calls[0][1] is True
    assert "지표가 빠졌습니다" in llm.calls[1][0][-1]["content"]


def test_score_note_incomplete_not_cached():
    partial = json.dumps({"scores": {"경제성": 5, "실현 가능성": "없음"}})
    cache, llm = JsonCache(), ScriptedChat(partial)
    s = score_note("q", CRIT, cand(), llm, cache, max_retries=1)
    assert s.incomplete and not s.failed and s.composite == 5.0
    assert s.scores["독창성"] is None and len(llm.calls) == 2
    score_note("q", CRIT, cand(), llm, cache, max_retries=1)
    assert len(llm.calls) == 4                                      # 캐시되지 않았으므로 다시 호출


def test_score_note_total_failure():
    llm = ScriptedChat("완전 쓰레기", "또 쓰레기")
    s = score_note("q", CRIT, cand(), llm, JsonCache(), max_retries=1)
    assert s.failed and s.composite is None and all(v is None for v in s.scores.values())


def test_score_note_cache_hit_and_key_sensitivity():
    reply = json.dumps({"scores": {"경제성": 1, "실현 가능성": 2, "독창성": 3, "추가": 4}, "reason": "r"})
    cache, llm = JsonCache(), ScriptedChat(reply)
    score_note("q", CRIT, cand(), llm, cache)
    again = score_note("q", CRIT, cand(), llm, cache)
    assert again.cached and len(llm.calls) == 1 and again.reason == "r"
    score_note("q", CRIT, cand(ctx="다른 발췌"), llm, cache)           # 발췌가 다르면 다시 호출
    score_note("q2", CRIT, cand(), llm, cache)                      # 질문이 다르면 다시 호출
    other = Criteria(CRIT.core, CRIT.metrics + [Criterion("추가")])
    score_note("q", other, cand(), llm, cache)                      # 지표가 다르면 다시 호출
    assert len(llm.calls) == 4


def test_disk_cache_persists_and_skips_broken_lines(tmp_path):
    path = tmp_path / "c" / "cache.jsonl"
    c1 = JsonCache(path)
    c1.set("k1", {"a": 1})
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"k": "broken", "v": \n')                         # 중간에 끊긴 줄
    c2 = JsonCache(path)
    assert c2.get("k1") == {"a": 1} and c2.get("broken") is None
    assert make_key("a", 1) == make_key("a", 1) != make_key("a", 2)


def test_sort_scored_order():
    def sn(title, vals, s1=0.5):
        return ScoredNote(cand(title, s1=s1), dict(zip(["경제성", "실현 가능성", "독창성"], vals)))
    items = [sn("fail", [None, None, None], 0.9), sn("low", [1, 1, 1]), sn("high", [9, 9, 9]),
             sn("tie_low_s1", [5, 5, 5], 0.4), sn("tie_high_s1", [5, 5, 5], 0.8)]
    assert [s.candidate.title for s in sort_scored(items)] == ["high", "tie_high_s1", "tie_low_s1", "low", "fail"]


# ---------------------------------------------------------------- 전체 흐름
def test_run_sieve_end_to_end_and_second_run_uses_cache(searcher, tmp_path):
    llm, cache = RouterChat(), JsonCache(tmp_path / "cache.jsonl")
    progress: list = []
    res = run_sieve("좋은 아이디어는?", searcher, llm, cache, n=4, context_chars=400,
                    progress=lambda d, t: progress.append((d, t)))
    assert res.criteria.core.name == "실현 가능성" and res.n_notes_total == 4
    assert len(res.candidates) == len(res.scored) == 4
    assert res.scored[0].candidate.title == "alpha" and res.scored[0].composite == 9.0
    assert all(s.composite == 2.0 for s in res.scored[1:])
    assert progress[-1] == (4, 4) and res.n_failed == 0 and res.cache_hits == 0
    n_calls = len(llm.calls)                                        # 지표 1 + 채점 4
    assert n_calls == 5

    res2 = run_sieve("좋은 아이디어는?", searcher, llm, JsonCache(tmp_path / "cache.jsonl"),
                     n=4, context_chars=400)
    assert len(llm.calls) == n_calls and res2.cache_hits == 5      # 디스크 캐시에서 전부 복원
    assert [s.candidate.title for s in res2.scored] == [s.candidate.title for s in res.scored]


def test_score_candidates_progress_and_order():
    reply = json.dumps({"scores": {"경제성": 4, "실현 가능성": 4, "독창성": 4}})
    out = score_candidates("q", CRIT, [cand("a"), cand("b")], ScriptedChat(reply), JsonCache())
    assert len(out) == 2 and all(s.composite == 4.0 for s in out)
