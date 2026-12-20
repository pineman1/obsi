from pathlib import Path

import pytest

from dtwin.chunker import ChunkParams
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.index import build_index
from dtwin.rag import (
    NO_ANSWER, SYSTEM_PROMPT, answer_question, build_context, build_messages, verify_citations,
)
from dtwin.search import Searcher
from dtwin.vault import load_vault

P = ChunkParams(max_chars=300, min_chars=40, overlap=30)


class FakeChat:
    model_name = "fake-chat"

    def __init__(self, reply: str):
        self.reply, self.calls = reply, []

    def chat(self, messages):
        self.calls.append(messages)
        return self.reply


@pytest.fixture
def searcher(tmp_path):
    v = tmp_path / "vault"
    for name, body in {"pid": "비례 적분 미분 제어기. " * 15, "bode": "주파수 응답 보드 선도. " * 15}.items():
        p = v / f"10. G/11 A/{name}.md"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# {name}\n{body}", encoding="utf-8")
    notes = load_vault(Config(vault_path=v, exclude_folders=[])).notes
    emb = HashEmbedder()
    build_index(notes, emb, P, tmp_path / "idx")
    return Searcher(tmp_path / "idx", emb)


# ---------------------------------------------------------------- verify_citations
def test_all_sentences_cited():
    text, bad = verify_citations("PID는 세 항으로 이루어진다 [1]. 보드 선도는 주파수 응답이다 [2][1].", 2)
    assert bad == [] and "⚠" not in text


def test_uncited_sentence_flagged():
    text, bad = verify_citations("근거 있는 문장입니다 [1]. 근거 없는 일반 상식 문장입니다.", 2)
    assert len(bad) == 1 and "일반 상식" in bad[0]
    assert text.endswith("⚠") and text.count("⚠") == 1


def test_out_of_range_citation_flagged():
    _, bad = verify_citations("존재하지 않는 자료를 인용한 문장입니다 [9].", 3)
    assert len(bad) == 1


def test_citation_after_period_is_accepted():
    text, bad = verify_citations("마침표 뒤에 인용이 붙은 문장입니다. [1]", 2)
    assert bad == [] and "⚠" not in text


def test_bullets_headings_and_short_labels():
    ans = "## 요약\n- 첫째 항목은 PID 제어입니다 [1]\n- 둘째 항목은 근거가 없습니다\n결론:"
    text, bad = verify_citations(ans, 2)
    assert len(bad) == 1 and "둘째" in bad[0]
    assert "## 요약" in text and text.splitlines()[-1] == "결론:"


def test_no_answer_sentence_not_flagged():
    text, bad = verify_citations(NO_ANSWER, 3)
    assert bad == [] and text == NO_ANSWER


# ---------------------------------------------------------------- 프롬프트
def test_build_messages_numbers_sources(searcher):
    hits = searcher.search("PID", k=3)
    msgs = build_messages("PID가 뭐야?", hits)
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    user = msgs[1]["content"]
    assert "[1] 노트:" in user and "[2] 노트:" in user
    assert user.rstrip().endswith("[질문]\nPID가 뭐야?")
    assert NO_ANSWER in SYSTEM_PROMPT
    assert build_context(hits).count("경로:") == len(hits)


# ---------------------------------------------------------------- answer_question
def test_answer_with_citations(searcher):
    llm = FakeChat("PID는 비례, 적분, 미분 항으로 구성된다 [1].")
    res = answer_question("PID란?", searcher, llm, k=3)
    assert not res.refused and res.ungrounded == [] and res.sources
    assert len(llm.calls) == 1


def test_answer_flags_ungrounded(searcher):
    llm = FakeChat("노트에 있는 내용입니다 [1]. 하지만 이것은 제 사전 지식입니다.")
    res = answer_question("PID란?", searcher, llm, k=3)
    assert len(res.ungrounded) == 1 and "⚠" in res.answer
    assert res.raw_answer.count("⚠") == 0


def test_llm_refusal_is_detected(searcher):
    res = answer_question("양자역학?", searcher, FakeChat(NO_ANSWER), k=3)
    assert res.refused and res.answer == NO_ANSWER


def test_no_hits_skips_llm(searcher):
    llm = FakeChat("호출되면 안 됨")
    res = answer_question("질문", searcher, llm, k=3, min_score=2.0)   # 코사인은 2를 못 넘음
    assert res.refused and llm.calls == []


def test_citation_normalization_keeps_spaces_between_sentences():
    text, bad = verify_citations("장점은 이것이다. [1][4]단점은 저것이다. [1]", 4)
    assert bad == []
    assert text == "장점은 이것이다 [1][4]. 단점은 저것이다 [1]."


def test_prompt_forbids_changing_direction_and_mixing():
    assert "방향이나 조건을 바꾸거나" in SYSTEM_PROMPT
