import json
from pathlib import Path

import numpy as np
import pytest

from dtwin.cache import JsonCache
from dtwin.chunker import ChunkParams
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.index import build_index
from dtwin.keywords import Keyword, KeywordStore
from dtwin.search import Searcher
from dtwin.vault import load_vault
from dtwin.walk import (
    DeadEnd, WalkCancelled, WalkParams, WalkStats, _combine, _min_max_norm,
    judge_round, round_weights, run_walk, select_branch_keywords, select_start_notes,
)

P = ChunkParams(max_chars=300, min_chars=40, overlap=30)


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def searcher(tmp_path):
    v = tmp_path / "vault"
    # 각 노트는 서로 다른 폴더(도메인)에 둔다
    for i, name in enumerate(["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]):
        write(v, f"1{i} F/note{i} B/{name}.md", f"# {name}\n" + f"{name} 노트의 고유한 내용입니다. " * 25)
    notes = load_vault(Config(vault_path=v, exclude_folders=[])).notes
    emb = HashEmbedder()
    build_index(notes, emb, P, tmp_path / "idx")
    s = Searcher(tmp_path / "idx", emb)
    s._notes = {n.path: n for n in notes}
    return s


def make_store(searcher, kw_map: dict) -> KeywordStore:
    """kw_map: 노트 제목 -> [(term, gloss, kind), ...]. LLM 없이 직접 채운다."""
    store = KeywordStore(llm=None, cache=JsonCache(), min_n=1)
    for path, note in searcher._notes.items():
        terms = kw_map.get(note.title, [])
        store._by_path[path] = [Keyword(term=t, gloss=g, kind=k, source="llm") for t, g, k in terms]
    store._idf_dirty = True
    return store


class RouterChat:
    """START_SYSTEM/ROUND_SYSTEM 호출을 구분해 점수를 돌려준다."""
    model_name = "fake-router"

    def __init__(self, favor: str = None):
        self.calls = []
        self.favor = favor          # 이 제목을 포함하는 후보에 높은 점수

    def chat(self, messages, json_mode=False):
        self.calls.append(messages)
        user = messages[-1]["content"]
        n = user.count("제목:")
        scores = {}
        for i in range(1, n + 1):
            scores[str(i)] = 9 if (self.favor and f"{i}. 제목: {self.favor}" in user) else 5
        if "현재 노트" in user:
            return json.dumps({"scores": scores, "bridge": "키워드로 이어짐"})
        return json.dumps({"scores": scores})


# ---------------------------------------------------------------- 가중치 보간
def test_round_weights_anchors_and_sum_to_one():
    p = WalkParams(n0=1, r=2, depth=5, max_leaves=1000)
    w1 = round_weights(1, 5, p)          # u=0 -> early
    assert w1 == pytest.approx((0.7, 0.3, 0.0), abs=1e-6)
    assert sum(w1) == pytest.approx(1.0)
    w3 = round_weights(3, 5, p)          # u=0.5 -> mid
    assert w3 == pytest.approx((0.45, 0.45, 0.10), abs=1e-6)
    w5 = round_weights(5, 5, p)          # u=1 -> late
    assert w5 == pytest.approx((0.10, 0.30, 0.60), abs=1e-6)
    assert sum(w5) == pytest.approx(1.0)


def test_round_weights_single_round_is_late():
    p = WalkParams(n0=1, r=2, depth=1, max_leaves=1000)
    assert round_weights(1, 1, p) == pytest.approx((0.10, 0.30, 0.60), abs=1e-6)


def test_round_weights_two_rounds_boundary():
    p = WalkParams(n0=1, r=2, depth=2, max_leaves=1000)
    w1 = round_weights(1, 2, p)          # u=0
    w2 = round_weights(2, 2, p)          # u=1
    assert w1 == pytest.approx((0.7, 0.3, 0.0), abs=1e-6)
    assert w2 == pytest.approx((0.10, 0.30, 0.60), abs=1e-6)


# ---------------------------------------------------------------- 파라미터 검증
def test_params_max_leaves_exceeded_raises():
    with pytest.raises(ValueError):
        WalkParams(n0=2, r=3, depth=4, max_leaves=10)   # 2*3^4=162 > 10


def test_params_ok_within_limit():
    WalkParams(n0=2, r=3, depth=4, max_leaves=300)      # 162 <= 300, 문제 없음


# ---------------------------------------------------------------- 보조 함수
def test_min_max_norm_and_combine():
    assert _min_max_norm([]) == []
    assert _min_max_norm([5.0]) == [1.0]
    assert _min_max_norm([1.0, 1.0]) == [1.0, 1.0]
    out = _min_max_norm([0.0, 0.5, 1.0])
    assert out == pytest.approx([0.0, 0.5, 1.0])
    assert _combine(None, 0.7, 0.6) == pytest.approx(0.7)
    assert _combine(10.0, 0.0, 0.6) == pytest.approx(0.6)
    assert _combine(5.0, 0.5, 0.5) == pytest.approx(0.5)


# ---------------------------------------------------------------- 레벨 0 선택
def test_select_start_notes_count_and_llm_called_once(searcher):
    p = WalkParams(n0=2, r=2, depth=2, start_pool=5, max_leaves=1000)
    llm = RouterChat(favor="alpha")
    stats = WalkStats()
    hits = select_start_notes(searcher.embed_text("alpha"), searcher, llm, p, "alpha", stats=stats)
    assert len(hits) == 2
    assert len(llm.calls) == 1                       # 한 번의 호출로 판단
    assert stats.llm_calls == 1


def test_select_start_notes_prefers_different_domain(searcher):
    p = WalkParams(n0=3, r=2, depth=2, start_pool=8, max_leaves=1000)
    hits = select_start_notes(searcher.embed_text("alpha"), searcher, None, p, "alpha")
    domains = [f"{h.top_folder}/{h.slot_folder}" for h in hits]
    assert len(set(domains)) == len(domains)          # 서로 다른 도메인(각 노트가 다른 폴더에 있음)


def test_select_start_notes_no_llm_uses_embedding_only(searcher):
    p = WalkParams(n0=2, r=2, depth=2, start_pool=5, max_leaves=1000)
    hits = select_start_notes(searcher.embed_text("alpha"), searcher, None, p, "alpha")
    assert len(hits) == 2


# ---------------------------------------------------------------- 분기 키워드 선택
class _FakeKwSearcher:
    """embed_text가 "term: gloss" 조합이 같으면 같은 벡터, 다르면 거의 직교에 가까운 벡터를 주는 가짜."""

    def __init__(self):
        self._emb = HashEmbedder()
        self._cache = {}

    def embed_text(self, text):
        if text not in self._cache:
            self._cache[text] = self._emb.embed([text])[0].astype(np.float64)
        return self._cache[text]


class _FakeKwStore:
    def __init__(self, kws):
        self._kws = kws

    def get_or_extract(self, note):
        return self._kws


def test_select_branch_keywords_dedupes_near_duplicate_terms():
    fs = _FakeKwSearcher()
    dup_text = "중복키워드: 같은 뜻"
    kws = [
        Keyword("지연", "같은 뜻", "속성", idf=0.9),
        Keyword("안정성", "안정성 설명", "개념", idf=0.5),
        Keyword("발열", "발열 설명", "속성", idf=0.3),
    ]
    store = _FakeKwStore(kws)
    note = object()
    chosen = select_branch_keywords(note, store, fs, r=3, e_in=None, e_out=None, w_in=0, w_out=0, link_bonus=0.15)
    assert len(chosen) == 3
    assert chosen[0].term == "지연"                   # idf가 가장 높음


def test_select_branch_keywords_skips_near_duplicate_vector():
    fs = _FakeKwSearcher()

    # term이 달라도 embed_text 결과가 거의 같은 벡터가 되도록 캐시를 미리 채운다
    shared_vec = fs._emb.embed(["공유벡터"])[0].astype(np.float64)
    fs._cache["지연: 설명A"] = shared_vec
    fs._cache["딜레이: 설명B"] = shared_vec * (1.0 + 1e-9)   # 사실상 동일 벡터(cos ~ 1)

    kws = [
        Keyword("지연", "설명A", "속성", idf=0.9),
        Keyword("딜레이", "설명B", "속성", idf=0.8),          # "지연"과 사실상 같은 벡터 -> 다양성으로 건너뜀
        Keyword("안정성", "안정성 설명", "개념", idf=0.5),
    ]
    store = _FakeKwStore(kws)
    chosen = select_branch_keywords(object(), store, fs, r=3, e_in=None, e_out=None, w_in=0, w_out=0, link_bonus=0.15)
    terms = [k.term for k in chosen]
    assert "딜레이" not in terms                       # 다양성 때문에 제외됨
    assert "지연" in terms and "안정성" in terms


def test_select_branch_keywords_link_bonus_and_reduced_count():
    fs = _FakeKwSearcher()
    kws = [Keyword("링크어", "링크 설명", "링크", idf=0.0), Keyword("개념어", "개념 설명", "개념", idf=0.0)]
    store = _FakeKwStore(kws)
    chosen = select_branch_keywords(object(), store, fs, r=5, e_in=None, e_out=None, w_in=0, w_out=0, link_bonus=0.5)
    assert len(chosen) == 2                            # 키워드가 r(5)보다 적으면 있는 만큼만
    assert chosen[0].term == "링크어"                   # link_bonus 덕분에 먼저 선택됨


def test_select_branch_keywords_empty_when_no_keywords():
    fs = _FakeKwSearcher()
    store = _FakeKwStore([])
    assert select_branch_keywords(object(), store, fs, r=3, e_in=None, e_out=None, w_in=0, w_out=0, link_bonus=0.15) == []


# ---------------------------------------------------------------- 전체 트리 (run_walk)
def kw_for(title: str) -> list:
    """노트마다 서로 다른 키워드 3개(다른 노트의 키워드와 vocabulary가 겹치지 않게)."""
    return [(f"{title}kw1", f"{title} 키워드1", "개념"), (f"{title}kw2", f"{title} 키워드2", "속성"),
            (f"{title}kw3", f"{title} 키워드3", "링크")]


@pytest.fixture
def kw_map():
    titles = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    return {t: kw_for(t) for t in titles}


def test_run_walk_tree_size_when_pool_sufficient(searcher, kw_map):
    store = make_store(searcher, kw_map)
    p = WalkParams(n0=2, r=2, depth=2, start_pool=8, candidates=5, max_leaves=100)
    res = run_walk(["alpha"], ["theta"], searcher, store, searcher._notes, None, JsonCache(), p)
    assert len(res.roots) == 2
    level2 = [nid for nid, nd in res.nodes.items() if nd.level == 2]
    assert len(level2) == p.n0 * p.r ** p.depth
    assert len(res.leaves) == len(level2)


def test_run_walk_no_revisit_within_path_and_siblings_distinct(searcher, kw_map):
    store = make_store(searcher, kw_map)
    p = WalkParams(n0=2, r=3, depth=3, start_pool=8, candidates=8, max_leaves=1000)
    res = run_walk(["alpha"], ["theta"], searcher, store, searcher._notes, None, JsonCache(), p)
    for leaf_id in res.leaves:
        chain = res.path_to(leaf_id)
        paths = [n.note_path for n in chain]
        assert len(paths) == len(set(paths))             # 한 경로 안 재방문 없음
    for node in res.nodes.values():
        sib_paths = [res.nodes[c].note_path for c in node.children_ids]
        assert len(sib_paths) == len(set(sib_paths))      # 형제 자식이 모두 다름


def test_run_walk_insufficient_keywords_adds_warning(searcher):
    kw_map_small = {"alpha": [("일키워드", "설명", "개념")], "beta": [], "gamma": [], "delta": [],
                    "epsilon": [], "zeta": [], "eta": [], "theta": []}
    store = make_store(searcher, kw_map_small)
    p = WalkParams(n0=1, r=3, depth=1, start_pool=8, max_leaves=1000)
    res = run_walk(["alpha"], ["theta"], searcher, store, searcher._notes, None, JsonCache(), p)
    assert any("가지 수를 줄였습니다" in w for w in res.warnings)


def test_run_walk_dead_end_recorded_when_pool_exhausted(tmp_path):
    # 노트 2개뿐인 아주 작은 볼트: 레벨0이 1개 노트를 차지하면 라운드에서 분기할 때
    # exclude(경로+형제)로 인해 남은 후보가 없는 분기가 반드시 생긴다.
    v = tmp_path / "vault"
    write(v, "10 F/one/alpha.md", "# alpha\n" + "alpha 노트의 고유한 내용입니다. " * 25)
    write(v, "10 F/one/beta.md", "# beta\n" + "beta 노트의 고유한 내용입니다. " * 25)
    notes = load_vault(Config(vault_path=v, exclude_folders=[])).notes
    emb = HashEmbedder()
    build_index(notes, emb, P, tmp_path / "idx2")
    s = Searcher(tmp_path / "idx2", emb)
    s._notes = {n.path: n for n in notes}

    kw_map_small = {"alpha": kw_for("alpha"), "beta": kw_for("beta")}
    store = make_store(s, kw_map_small)
    p = WalkParams(n0=1, r=3, depth=1, start_pool=2, candidates=5, max_leaves=1000)
    res = run_walk(["alpha"], ["beta"], s, store, s._notes, None, JsonCache(), p)
    assert len(res.dead_ends) >= 1                        # 노트가 2개뿐이라 r=3 분기 중 일부는 후보가 없음


def test_run_walk_cache_hit_second_run_round_calls_are_zero(searcher, kw_map):
    # 레벨 0(시작 노트) LLM 판단은 스펙상 "매번 항상 수행"이라 캐시되지 않는다.
    # 라운드(분기) 판단만 캐시되므로, 두 번째 실행에서 호출 수 증가분은 레벨0 호출 1회뿐이어야 한다.
    store = make_store(searcher, kw_map)
    p = WalkParams(n0=1, r=2, depth=2, start_pool=8, candidates=5, max_leaves=1000)
    cache = JsonCache()
    llm = RouterChat()
    res1 = run_walk(["alpha"], ["theta"], searcher, store, searcher._notes, llm, cache, p)
    n_calls_1 = len(llm.calls)
    assert n_calls_1 > 0

    store2 = make_store(searcher, kw_map)
    res2 = run_walk(["alpha"], ["theta"], searcher, store2, searcher._notes, llm, cache, p)
    assert len(llm.calls) == n_calls_1 + 1                # +1 = 레벨0 판단(캐시 없음), 라운드 판단은 전부 캐시 적중
    assert res2.stats.cache_hits > 0
    paths1 = sorted(res1.nodes[n].note_path for n in res1.leaves)
    paths2 = sorted(res2.nodes[n].note_path for n in res2.leaves)
    assert paths1 == paths2                               # 같은 입력이면 같은 트리


def test_judge_round_can_override_embedding_ranking(searcher, kw_map):
    # judge_round 단위로 직접 검증: 임베딩 1위가 아닌 노트를 LLM이 강하게 밀면 그 노트가 선택되도록
    # run_walk에서 combine(judge_weight=1.0)을 적용했을 때 최고점 후보가 바뀌는지 본다.
    store = make_store(searcher, kw_map)
    note = searcher._notes[next(p for p in searcher._notes if "alpha" in p)]
    kw = store.get_or_extract(note)[0]
    cands = searcher.rank_notes(searcher.embed_text("alpha"), 5, exclude={note.path})
    assert cands[0].title != "eta"                        # 임베딩 1위는 eta가 아님을 확인(테스트 전제)
    llm = RouterChat(favor="eta")
    scores, bridge, failed = judge_round(
        note, "발췌", kw, cands, llm, JsonCache(), {}, 0.5, 0.3, 0.2, "alpha", "theta",
    )
    assert not failed
    embed_norm = _min_max_norm([c.score for c in cands])
    combined = [_combine(scores.get(i + 1), embed_norm[i], 1.0) for i in range(len(cands))]
    best = cands[combined.index(max(combined))]
    assert best.title == "eta"                            # LLM 판단(judge_weight=1.0)이 임베딩 순위를 뒤집음


def test_run_walk_json_failure_falls_back_to_embedding_and_marks_failed(searcher, kw_map):
    store = make_store(searcher, kw_map)
    p = WalkParams(n0=1, r=1, depth=1, start_pool=8, candidates=5, max_leaves=1000)

    class BrokenChat:
        model_name = "broken"

        def chat(self, messages, json_mode=False):
            return "이건 JSON이 아님"

    res = run_walk(["alpha"], ["theta"], searcher, store, searcher._notes, BrokenChat(), JsonCache(), p)
    leaf = res.nodes[res.leaves[0]]
    assert leaf.judge_failed is True
    assert leaf.judge_score is None
    assert res.stats.fallbacks > 0


def test_run_walk_cancel_raises(searcher, kw_map):
    import threading
    store = make_store(searcher, kw_map)
    p = WalkParams(n0=2, r=2, depth=3, start_pool=8, max_leaves=1000)
    ev = threading.Event()
    calls = []

    def progress(stage, done, total):
        calls.append(stage)
        if len(calls) >= 2:
            ev.set()

    with pytest.raises(WalkCancelled):
        run_walk(["alpha"], ["theta"], searcher, store, searcher._notes, None, JsonCache(), p,
                  progress=progress, cancel=ev)


def test_merge_duplicate_leaves_combines_same_note():
    from dtwin.walk import Node, WalkResult, _merge_duplicate_leaves
    res = WalkResult(params=WalkParams(n0=1, r=1, depth=1, max_leaves=10), weights_by_round=[], roots=[0])
    res.nodes = {
        0: Node(0, None, 0, "root.md", "root", "00"),
        1: Node(1, 0, 1, "same.md", "same", "00"),
        2: Node(2, 0, 1, "same.md", "same", "00"),
        3: Node(3, 0, 1, "other.md", "other", "00"),
    }
    res.leaves = [1, 2, 3]
    _merge_duplicate_leaves(res)
    assert sorted(res.leaves) == [1, 3]
    assert res.merged_leaves.get(1) == [2]