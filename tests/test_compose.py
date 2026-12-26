import hashlib
import json
from pathlib import Path

import pytest

from dtwin.cache import JsonCache
from dtwin.chunker import ChunkParams
from dtwin.compose import (
    ComposedSentence, ComposeCancelled, check_bridges, compose_all, flatten_order,
    generate_sentence, order_sentences, reflect_count,
)
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.index import build_index
from dtwin.models import Note
from dtwin.search import Searcher
from dtwin.vault import load_vault
from dtwin.walk import Node, WalkParams, WalkResult, WalkStats

P = ChunkParams(max_chars=300, min_chars=40, overlap=30)


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def searcher(tmp_path):
    v = tmp_path / "vault"
    names = {"alpha": "지연 문제를 다룬 노트입니다. 지연은 중요합니다.",
             "beta": "안정성에 대한 노트. 시스템이 안정적이어야 합니다.",
             "gamma": "새로운 제품 아이디어 노트."}
    for name, body in names.items():
        write(v, f"10 F/{name}.md", f"# {name}\n" + (body + " ") * 10)
    notes = load_vault(Config(vault_path=v, exclude_folders=[])).notes
    emb = HashEmbedder()
    build_index(notes, emb, P, tmp_path / "idx")
    s = Searcher(tmp_path / "idx", emb)
    s._notes = {n.path: n for n in notes}
    return s


def make_tree(searcher) -> WalkResult:
    """alpha -(지연)-> beta -(안정성)-> gamma"""
    paths = {n.title: p for p, n in searcher._notes.items()}
    nodes = {
        0: Node(0, None, 0, paths["alpha"], "alpha", "10"),
        1: Node(1, 0, 1, paths["beta"], "beta", "10", bridge_term="지연", bridge_text="alpha에서 지연으로 이어짐",
                judge_score=7.0, embed_score=0.6),
        2: Node(2, 1, 2, paths["gamma"], "gamma", "10", bridge_term="안정성", bridge_text="beta에서 안정성으로 이어짐",
                judge_score=5.0, embed_score=0.4),
    }
    nodes[0].children_ids = [1]
    nodes[1].children_ids = [2]
    return WalkResult(
        params=WalkParams(n0=1, r=1, depth=2, max_leaves=10), weights_by_round=[(1, 0, 0), (0.5, 0.3, 0.2)],
        roots=[0], nodes=nodes, leaves=[2], stats=WalkStats(),
    )


class ScriptedChat:
    model_name = "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, json_mode=False):
        self.calls.append(messages)
        i = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[i]


def sentence_json(text, used=None) -> str:
    return json.dumps({"sentence": text, "used_notes": used or [1, 2, 3]}, ensure_ascii=False)


# ---------------------------------------------------------------- 문장 생성
def test_generate_sentence_normal(searcher):
    tree = make_tree(searcher)
    path = tree.path_to(2)
    llm = ScriptedChat(sentence_json("지연과 안정성을 함께 고려한 아이디어."))
    cache = JsonCache()
    sent = generate_sentence(path, ["지연"], ["새 아이디어"], llm, cache, searcher, searcher._notes)
    assert sent.text == "지연과 안정성을 함께 고려한 아이디어." and not sent.fallback and not sent.cached
    assert sent.used_notes == [1, 2, 3]
    assert len(llm.calls) == 1


def test_generate_sentence_json_failure_then_retry_success(searcher):
    tree = make_tree(searcher)
    path = tree.path_to(2)
    llm = ScriptedChat("이건 JSON이 아님", sentence_json("재시도 후 성공."))
    sent = generate_sentence(path, ["지연"], ["새 아이디어"], llm, JsonCache(), searcher, searcher._notes)
    assert sent.text == "재시도 후 성공." and not sent.fallback
    assert len(llm.calls) == 2


def test_generate_sentence_fallback_when_llm_none(searcher):
    tree = make_tree(searcher)
    path = tree.path_to(2)
    sent = generate_sentence(path, ["지연"], ["새 아이디어"], None, JsonCache(), searcher, searcher._notes)
    assert sent.fallback and "alpha" in sent.text and "gamma" in sent.text


def test_generate_sentence_fallback_when_json_always_fails(searcher):
    tree = make_tree(searcher)
    path = tree.path_to(2)
    llm = ScriptedChat("쓰레기")
    sent = generate_sentence(path, ["지연"], ["새 아이디어"], llm, JsonCache(), searcher, searcher._notes, max_retries=1)
    assert sent.fallback and not sent.cached


def test_generate_sentence_respects_max_chars(searcher):
    tree = make_tree(searcher)
    path = tree.path_to(2)
    long_text = "가" * 300
    llm = ScriptedChat(sentence_json(long_text))
    sent = generate_sentence(path, ["지연"], ["새 아이디어"], llm, JsonCache(), searcher, searcher._notes, max_chars=20)
    assert len(sent.text) <= 20


def test_generate_sentence_cache_hit_zero_llm_calls(searcher):
    tree = make_tree(searcher)
    path = tree.path_to(2)
    llm = ScriptedChat(sentence_json("캐시 테스트 문장."))
    cache = JsonCache()
    generate_sentence(path, ["지연"], ["새 아이디어"], llm, cache, searcher, searcher._notes)
    assert len(llm.calls) == 1
    sent2 = generate_sentence(path, ["지연"], ["새 아이디어"], llm, cache, searcher, searcher._notes)
    assert sent2.cached and len(llm.calls) == 1


# ---------------------------------------------------------------- 다리 확인
def test_check_bridges_confirmed_when_term_in_parent_body(searcher):
    tree = make_tree(searcher)
    path = tree.path_to(2)
    checks = check_bridges(path, searcher, searcher._notes, min_cos=0.35)
    assert len(checks) == 2
    assert checks[0].term == "지연" and checks[0].status == "확인됨"   # alpha 본문에 "지연" 포함


def test_check_bridges_weak_when_term_absent_and_low_cosine(searcher):
    tree = make_tree(searcher)
    # 두 번째 노드의 다리를 본문에 전혀 없는 용어로 바꾼다
    tree.nodes[2].bridge_term = "전혀다른용어그무엇"
    path = tree.path_to(2)
    checks = check_bridges(path, searcher, searcher._notes, min_cos=0.99)   # 임계값을 높여 "약함" 유도
    assert checks[1].status == "약함"


def test_reflect_count_counts_bridge_terms_in_sentence():
    path_terms = ["지연", "안정성"]

    class FakeNode:
        def __init__(self, term):
            self.bridge_term = term

    nodes = [FakeNode(None)] + [FakeNode(t) for t in path_terms]
    assert reflect_count("지연과 안정성을 함께 고려하면", nodes) == 2
    assert reflect_count("아무 관련 없는 문장", nodes) == 0
    assert reflect_count("지연만 언급", nodes) == 1


# ---------------------------------------------------------------- 계층 정렬
def make_ordering_tree() -> tuple[WalkResult, dict]:
    """root -> {c1, c2} (각각 2개 잎). 총 4개 잎, 그룹 2개."""
    nodes = {
        0: Node(0, None, 0, "root.md", "root", "00"),
        1: Node(1, 0, 1, "c1.md", "c1", "00", bridge_term="k1"),
        2: Node(2, 0, 1, "c2.md", "c2", "00", bridge_term="k2"),
        10: Node(10, 1, 2, "l1.md", "l1", "00", bridge_term="lk1"),
        11: Node(11, 1, 2, "l2.md", "l2", "00", bridge_term="lk2"),
        20: Node(20, 2, 2, "l3.md", "l3", "00", bridge_term="lk3"),
        21: Node(21, 2, 2, "l4.md", "l4", "00", bridge_term="lk4"),
    }
    nodes[0].children_ids = [1, 2]
    nodes[1].children_ids = [10, 11]
    nodes[2].children_ids = [20, 21]
    tree = WalkResult(
        params=WalkParams(n0=1, r=2, depth=2, max_leaves=100), weights_by_round=[(1, 0, 0), (0.5, 0.3, 0.2)],
        roots=[0], nodes=nodes, leaves=[10, 11, 20, 21], stats=WalkStats(),
    )
    sentences = {
        10: ComposedSentence(10, "문장열(leaf10)"),
        11: ComposedSentence(11, "문장열(leaf11)"),
        20: ComposedSentence(20, "문장열(leaf20)"),
        21: ComposedSentence(21, "문장열(leaf21)"),
    }
    return tree, sentences


class ReverseOrderChat:
    """항상 입력 순서를 뒤집는다 (검증 가능한 비자명 순서)."""
    model_name = "reverse"

    def __init__(self):
        self.calls = []

    def chat(self, messages, json_mode=False):
        self.calls.append(messages)
        user = messages[-1]["content"]
        n = user.count("\n\n") + 1 if user.strip() else 0
        n = len([ln for ln in user.split("\n\n") if ln.strip()])
        order = list(range(n, 0, -1))
        return json.dumps({"order": order})


def test_order_sentences_applies_valid_permutation_and_preserves_multiset():
    tree, sentences = make_ordering_tree()
    llm = ReverseOrderChat()
    group = order_sentences(tree, list(sentences.values()), llm, JsonCache())
    order = flatten_order(group)
    assert sorted(order) == sorted(sentences.keys())           # 문장 집합이 그대로(멀티셋 동일)
    assert len(order) == 4


def test_order_sentences_call_count_matches_group_count():
    # r=2, n=2 트리에서 그룹 수: 잎 레벨 2그룹(c1의 자식들, c2의 자식들) + 루트 레벨 1그룹(c1,c2 비교) = 3
    tree, sentences = make_ordering_tree()
    llm = ReverseOrderChat()
    order_sentences(tree, list(sentences.values()), llm, JsonCache())
    assert len(llm.calls) == 3


def test_order_sentences_invalid_permutation_falls_back_and_keeps_order():
    tree, sentences = make_ordering_tree()

    class BadOrderChat:
        model_name = "bad"

        def __init__(self):
            self.calls = []

        def chat(self, messages, json_mode=False):
            self.calls.append(messages)
            return json.dumps({"order": [1, 1]})   # 중복 -> 유효하지 않은 순열

    llm = BadOrderChat()
    group = order_sentences(tree, list(sentences.values()), llm, JsonCache(), max_retries=0)
    order = flatten_order(group)
    assert sorted(order) == sorted(sentences.keys())


def test_order_sentences_no_llm_keeps_original_order():
    tree, sentences = make_ordering_tree()
    group = order_sentences(tree, list(sentences.values()), None, JsonCache())
    order = flatten_order(group)
    assert sorted(order) == sorted(sentences.keys())


def test_order_sentences_cache_hit_zero_calls_second_run():
    tree, sentences = make_ordering_tree()
    cache = JsonCache()
    llm = ReverseOrderChat()
    order_sentences(tree, list(sentences.values()), llm, cache)
    n1 = len(llm.calls)
    order_sentences(tree, list(sentences.values()), llm, cache)
    assert len(llm.calls) == n1                                # 캐시 적중 -> 추가 호출 없음


def test_order_sentences_single_leaf_group_no_llm_call():
    nodes = {0: Node(0, None, 0, "root.md", "root", "00")}
    nodes[0].children_ids = []
    tree = WalkResult(
        params=WalkParams(n0=1, r=1, depth=1, max_leaves=10),
        weights_by_round=[], roots=[0], nodes=nodes, leaves=[0], stats=WalkStats(),
    )
    sentences = [ComposedSentence(0, "유일한 문장")]
    llm = ReverseOrderChat()
    group = order_sentences(tree, sentences, llm, JsonCache())
    assert flatten_order(group) == [0]
    assert len(llm.calls) == 0                                  # 그룹 크기 1 -> 정렬 호출 불필요


# ---------------------------------------------------------------- compose_all (end-to-end)
class FullRouterChat:
    """문장 생성/정렬 호출을 구분해서 응답한다."""
    model_name = "router"

    def __init__(self):
        self.calls = []

    def chat(self, messages, json_mode=False):
        self.calls.append(messages)
        user = messages[-1]["content"]
        if "[경로]" in user:
            return json.dumps({"sentence": "생성된 문장입니다.", "used_notes": [1, 2, 3]})
        n = len([ln for ln in user.split("\n\n") if ln.strip()])
        return json.dumps({"order": list(range(1, n + 1))})


def test_compose_all_end_to_end(searcher):
    tree = make_tree(searcher)
    llm = FullRouterChat()
    result = compose_all(
        tree, searcher, searcher._notes, llm, JsonCache(), JsonCache(), ["지연"], ["새 아이디어"],
    )
    assert len(result.leaves) == 1
    leaf = result.leaves[2]
    assert leaf.sentence.text == "생성된 문장입니다."
    assert len(leaf.bridges) == 2
    assert result.ordered_leaf_ids == [2]
    assert result.stats.llm_calls == len(llm.calls)


def test_compose_all_progress_callback(searcher):
    tree = make_tree(searcher)
    llm = FullRouterChat()
    stages = []
    compose_all(
        tree, searcher, searcher._notes, llm, JsonCache(), JsonCache(), ["지연"], ["새 아이디어"],
        progress=lambda stage, d, t: stages.append((stage, d, t)),
    )
    assert any(s[0] == "compose" for s in stages)
    assert any(s[0] == "order" for s in stages)


def test_compose_all_cancel_raises(searcher):
    import threading
    tree = make_tree(searcher)
    llm = FullRouterChat()
    ev = threading.Event()
    ev.set()
    with pytest.raises(ComposeCancelled):
        compose_all(
            tree, searcher, searcher._notes, llm, JsonCache(), JsonCache(), ["지연"], ["새 아이디어"],
            cancel=ev,
        )


def test_compose_all_workers_parallel_same_result(searcher):
    tree = make_tree(searcher)
    llm1, llm2 = FullRouterChat(), FullRouterChat()
    r1 = compose_all(tree, searcher, searcher._notes, llm1, JsonCache(), JsonCache(), ["지연"], ["새 아이디어"], workers=1)
    r2 = compose_all(tree, searcher, searcher._notes, llm2, JsonCache(), JsonCache(), ["지연"], ["새 아이디어"], workers=2)
    assert r1.ordered_leaf_ids == r2.ordered_leaf_ids
    assert r1.leaves[2].sentence.text == r2.leaves[2].sentence.text


# ---------------------------------------------------------------- 소규모 end-to-end (walk -> compose -> report)
def test_walk_compose_report_end_to_end(searcher):
    from dtwin.keywords import Keyword, KeywordStore
    from dtwin.report import ReportParams, render_report
    from dtwin.walk import run_walk

    kw_map = {
        "alpha": [Keyword("지연", "지연 설명", "속성"), Keyword("타이밍", "타이밍 설명", "개념"), Keyword("링크어", "", "링크")],
        "beta": [Keyword("안정성", "안정성 설명", "개념"), Keyword("피드백", "피드백 설명", "속성"), Keyword("보강어", "", "링크")],
        "gamma": [Keyword("제품", "제품 설명", "개념"), Keyword("혁신", "혁신 설명", "속성"), Keyword("확장어", "", "링크")],
    }
    store = KeywordStore(llm=None, cache=JsonCache(), min_n=1)
    for path, note in searcher._notes.items():
        store._by_path[path] = kw_map[note.title]
    store._idf_dirty = True

    walk_params = WalkParams(n0=1, r=1, depth=2, start_pool=3, candidates=3, max_leaves=100)
    walk_result = run_walk(
        ["지연"], ["제품"], searcher, store, searcher._notes, None, JsonCache(), walk_params,
    )
    assert walk_result.leaves

    llm = FullRouterChat()
    composed = compose_all(
        walk_result, searcher, searcher._notes, llm, JsonCache(), JsonCache(), ["지연"], ["제품"],
    )
    assert composed.ordered_leaf_ids

    report_params = ReportParams(["지연"], ["제품"], walk_params)
    text = render_report(report_params, walk_result, composed)
    assert "지연" in text and "제품" in text
    assert "## 정렬된 문장" in text and "## 트리" in text
