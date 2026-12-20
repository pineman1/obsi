import json

from dtwin.insight import (
    SourceRef, build_key_messages, check_sentences, generate_insight, judge_sentence,
)
from dtwin.rag import NO_ANSWER
from dtwin.sieve import JsonCache


def src(i, title="A", ctx="전압은 3.5V이고 전류는 2A이다.") -> SourceRef:
    return SourceRef(index=i, title=title, note_path=f"{title}.md", context=ctx)


class ScriptedChat:
    """미리 정해진 응답을 순서대로 돌려준다. 마지막 응답은 반복."""
    model_name = "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, json_mode: bool = False):
        self.calls.append((messages, json_mode))
        i = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[i]


# ---------------------------------------------------------------- check_sentences
def test_check_sentences_detects_missing_and_out_of_range_citation():
    sources = [src(1)]
    text = "근거 있는 문장입니다 [1]. 근거 없는 문장입니다. 범위 밖 인용입니다 [9]."
    checks = check_sentences(text, sources)
    assert len(checks) == 3
    assert checks[0].has_citation and not checks[0].numeric_mismatch
    assert not checks[1].has_citation
    assert not checks[2].has_citation


def test_check_sentences_detects_numeric_mismatch():
    sources = [src(1, ctx="전압은 3.5V이다.")]
    text = "전압은 5V이다 [1]."
    checks = check_sentences(text, sources)
    assert len(checks) == 1 and checks[0].has_citation and checks[0].numeric_mismatch


def test_check_sentences_numeric_match_ok():
    sources = [src(1, ctx="전압은 3.5V이고 전류는 2A이다.")]
    text = "전압은 3.5V이다 [1]."
    checks = check_sentences(text, sources)
    assert checks[0].has_citation and not checks[0].numeric_mismatch


def test_build_key_messages_includes_problem_sentences_and_omits_goal_when_none():
    sources = [src(1)]
    msgs = build_key_messages("질문", None, sources)
    assert "[목표 조건]" not in msgs[1]["content"]
    msgs2 = build_key_messages("질문", "목표", sources, problem_sentences=["나쁜 문장 [1]"])
    assert "[목표 조건]" in msgs2[1]["content"] and "나쁜 문장" in msgs2[1]["content"]


# ---------------------------------------------------------------- judge_sentence
def test_judge_sentence_retries_then_unchecked():
    llm = ScriptedChat("쓰레기", "또 쓰레기", "또또 쓰레기")
    verdict, reason = judge_sentence("문장 [1]", [src(1)], llm, JsonCache(), max_retries=2)
    assert verdict == "unchecked" and len(llm.calls) == 3


def test_judge_sentence_cache_hit_avoids_second_call():
    good = json.dumps({"verdict": "supported", "reason": "r"})
    llm = ScriptedChat(good)
    cache = JsonCache()
    v1, _ = judge_sentence("문장 [1]", [src(1)], llm, cache)
    v2, _ = judge_sentence("문장 [1]", [src(1)], llm, cache)
    assert v1 == v2 == "supported" and len(llm.calls) == 1


# ---------------------------------------------------------------- generate_insight
def test_generate_insight_no_answer_is_refused():
    llm = ScriptedChat(NO_ANSWER)
    res = generate_insight("질문", [src(1)], llm, JsonCache())
    assert res.refused and res.text == NO_ANSWER


def test_generate_insight_empty_sources_refused_without_llm_call():
    llm = ScriptedChat("호출되면 안 됨")
    res = generate_insight("질문", [], llm, JsonCache())
    assert res.refused and llm.calls == []


class _VerdictBySentenceChat:
    model_name = "fake"

    def __init__(self, key_text: str):
        self.key_text = key_text
        self.calls = []

    def chat(self, messages, json_mode=False):
        self.calls.append((messages, json_mode))
        if json_mode:
            content = messages[-1]["content"]
            if "수치가 다른" in content:
                return json.dumps({"verdict": "unsupported", "reason": "불일치"})
            return json.dumps({"verdict": "supported", "reason": "ok"})
        return self.key_text


def test_generate_insight_marks_unsupported_and_strict_removes():
    sources = [src(1, ctx="전압은 3.5V이다.")]
    key_text = "첫 문장은 핵심 키이다 [1]. 수치가 다른 문장이다 [1]."

    llm = _VerdictBySentenceChat(key_text)
    res = generate_insight("질문", sources, llm, JsonCache(), max_regens=0)
    assert not res.refused
    assert "❌" in res.text
    assert res.summary.unsupported >= 1

    llm_strict = _VerdictBySentenceChat(key_text)
    res_strict = generate_insight("질문", sources, llm_strict, JsonCache(), max_regens=0, strict=True)
    assert "❌" not in res_strict.text and res_strict.summary.removed >= 1


class _ImprovingChat:
    """1회차는 unsupported 1개, 재생성(2회차)은 unsupported가 더 늘어나는 가짜 LLM -> 원본을 채택해야 함."""
    model_name = "fake"

    def __init__(self):
        self.n_key_calls = 0

    def chat(self, messages, json_mode=False):
        if json_mode:
            return json.dumps({"verdict": "unsupported", "reason": "x"})
        self.n_key_calls += 1
        if self.n_key_calls == 1:
            return "나쁜 문장이다 [1]. 두번째 문장이다 [1]."
        return "더 나쁜 문장이다 [1]. 세번째도 나쁘다 [1]. 네번째도 나쁘다 [1]."


def test_generate_insight_regenerates_only_when_improves():
    sources = [src(1, ctx="전압은 3.5V이다.")]
    llm = _ImprovingChat()
    res = generate_insight("질문", sources, llm, JsonCache(), max_regens=1, max_checked=8)
    assert res.raw_text == "나쁜 문장이다 [1]. 두번째 문장이다 [1]."


class _CountingVerdictChat:
    model_name = "fake"

    def __init__(self, key_text: str):
        self.key_text = key_text
        self.json_calls = 0

    def chat(self, messages, json_mode=False):
        if json_mode:
            self.json_calls += 1
            return json.dumps({"verdict": "supported", "reason": "ok"})
        return self.key_text


def test_generate_insight_cache_hit_skips_verdict_llm_calls():
    sources = [src(1, ctx="전압은 3.5V이다.")]
    key_text = "핵심 키 문장이다 [1]."
    cache = JsonCache()

    llm1 = _CountingVerdictChat(key_text)
    generate_insight("질문", sources, llm1, cache, max_regens=0)
    assert llm1.json_calls == 1

    llm2 = _CountingVerdictChat(key_text)
    generate_insight("질문", sources, llm2, cache, max_regens=0)
    assert llm2.json_calls == 0        # 캐시 적중으로 판정 호출 없음
