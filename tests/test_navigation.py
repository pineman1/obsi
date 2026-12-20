import json
import math
from pathlib import Path

import numpy as np
import pytest

from dtwin.chunker import ChunkParams
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.geometry import angle, normalize
from dtwin.index import build_index
from dtwin.navigation import (
    NavParams, NoteSpace, build_note_space, exploration_weight, navigate, run_navigation,
    sample_temperature,
)
from dtwin.search import Searcher
from dtwin.sieve import JsonCache
from dtwin.vault import load_vault

D = 6


def on_circle(deg: float, tilt_deg: float = 0.0) -> np.ndarray:
    """e0-e1 평면의 deg 위치. tilt_deg만큼 e2 쪽으로 기울인다 (평면 밖)."""
    a, b = math.radians(deg), math.radians(tilt_deg)
    v = np.zeros(D)
    v[0], v[1], v[2] = math.cos(a), math.sin(a) * math.cos(b), math.sin(a) * math.sin(b)
    return v


def make_space(entries) -> NoteSpace:
    """entries: (이름, 벡터, top, slot)"""
    return NoteSpace(
        paths=[f"{e[0]}.md" for e in entries],
        titles=[e[0] for e in entries],
        tops=[e[2] for e in entries],
        slots=[e[3] for e in entries],
        vectors=np.stack([normalize(e[1]) for e in entries]),
    )


Q, G = on_circle(0), on_circle(90)


def pool_of(space, score=0.0):
    return {p: score for p in space.paths}


def quiet(**kw) -> NavParams:
    base = dict(arrive_angle_deg=1.0, lam0=0.0, w_sieve=0.0)
    base.update(kw)
    return NavParams(**base)


# ---------------------------------------------------------------- 스케줄
def test_exploration_weight_linear_endpoints_and_monotone():
    p = NavParams(lam0=0.8, lam_mode="linear")
    vals = [exploration_weight(t, 5, p) for t in range(5)]
    assert vals[0] == pytest.approx(0.8) and vals[-1] == 0.0
    assert all(a >= b for a, b in zip(vals, vals[1:]))
    assert exploration_weight(0, 1, p) == 0.0          # 1스텝이면 처음부터 탐욕적


def test_exploration_weight_exp_and_none():
    p = NavParams(lam0=1.0, lam_mode="exp", lam_decay=0.5)
    assert exploration_weight(0, 5, p) == 1.0
    assert exploration_weight(2, 5, p) == pytest.approx(math.exp(-1.0))
    assert exploration_weight(0, 5, NavParams(lam_mode="none")) == 0.0
    assert exploration_weight(0, 5, NavParams(lam0=0.0)) == 0.0


def test_sample_temperature_anneals_to_zero():
    p = NavParams(sample_temp=2.0)
    assert sample_temperature(0, 4, p) == 2.0 and sample_temperature(3, 4, p) == 0.0
    assert sample_temperature(0, 4, NavParams(sample_temp=0.0)) == 0.0


def test_params_validation():
    for bad in (dict(max_steps=0), dict(lam_mode="x"), dict(domain_level="x"),
                dict(step_fraction=0.0), dict(step_fraction=1.5), dict(lam0=-1), dict(patience=0)):
        with pytest.raises(ValueError):
            NavParams(**bad)


# ---------------------------------------------------------------- 탐욕적 항해
def test_greedy_picks_note_closest_to_goal_and_arrives():
    space = make_space([(f"n{d}", on_circle(d), "10", "11") for d in (20, 40, 60, 80)])
    res = navigate(Q, G, space, pool_of(space), quiet(arrive_angle_deg=15.0))
    assert [s.title for s in res.steps] == ["n80"]
    assert res.stop_reason == "arrived"
    s = res.steps[0]
    assert s.dir_cos == pytest.approx(1.0) and s.progress == pytest.approx(80 / 90)
    assert s.angle_before_deg == pytest.approx(90.0) and s.angle_after_deg == pytest.approx(10.0)
    assert s.gain_deg == pytest.approx(80.0)
    assert res.final_angle_deg == pytest.approx(10.0)


def test_already_at_goal_does_not_move():
    space = make_space([("a", on_circle(40), "10", "11")])
    res = navigate(G, G, space, pool_of(space), NavParams())
    assert res.steps == [] and res.stop_reason == "arrived"


def test_empty_pool():
    space = make_space([("a", on_circle(40), "10", "11")])
    res = navigate(Q, G, space, {}, NavParams())
    assert res.stop_reason == "empty_pool" and res.steps == []
    assert navigate(Q, G, space, {"없는경로.md": 1.0}, NavParams()).stop_reason == "empty_pool"


def test_pool_restricts_candidates_and_visited_never_repeat():
    space = make_space([(f"n{d}", on_circle(d), "10", "11") for d in (20, 40, 60, 80)])
    pool = {"n20.md": 0.0, "n40.md": 0.0}                              # n80은 풀 밖
    res = navigate(Q, G, space, pool, quiet(max_steps=5, patience=99))
    titles = [s.title for s in res.steps]
    assert "n80" not in titles and "n60" not in titles
    assert len(titles) == len(set(titles)) == 2
    assert res.stop_reason == "pool_exhausted"


def test_stalled_when_no_progress_in_convergence_phase():
    space = make_space([(f"b{d}", on_circle(-d), "10", "11") for d in (30, 60, 90)])   # 전부 목표 반대편
    res = navigate(Q, G, space, pool_of(space), quiet(max_steps=5, patience=2))
    assert res.stop_reason == "stalled" and len(res.steps) == 2
    assert all(s.progress <= 0 for s in res.steps)


# ---------------------------------------------------------------- 탐험 -> 수렴
def explore_space():
    return make_space([
        ("A0", on_circle(10), "10", "11"),            # 질문과 가장 가까움 -> 홈 도메인 10/11
        ("A1", on_circle(70), "10", "11"),            # 같은 도메인, 방향 좋음
        ("B1", on_circle(50, tilt_deg=20), "20", "21"),   # 다른 도메인, 방향은 조금 나쁨
    ])


def test_home_domain_is_domain_of_nearest_note():
    res = navigate(Q, G, explore_space(), pool_of(explore_space()), quiet())
    assert res.home_domain == "10/11"


def test_exploration_bonus_pulls_toward_new_domain():
    space = explore_space()
    greedy = navigate(Q, G, space, pool_of(space), quiet(max_steps=1))
    explore = navigate(Q, G, space, pool_of(space), quiet(max_steps=2, lam0=1.0))
    assert greedy.steps[0].title == "A1"
    assert explore.steps[0].title == "B1" and explore.steps[0].phase == "탐험"
    assert explore.steps[0].explore == 1.0 and explore.steps[0].lam == pytest.approx(1.0)


def test_late_steps_converge_greedily_after_exploring():
    space = explore_space()
    res = navigate(Q, G, space, pool_of(space), quiet(max_steps=2, lam0=1.0))
    assert [s.title for s in res.steps] == ["B1", "A1"]
    assert [s.phase for s in res.steps] == ["탐험", "수렴"]
    assert res.steps[1].lam == 0.0
    assert res.steps[1].angle_after_deg < res.steps[1].angle_before_deg      # 수렴 단계는 목표에 가까워진다


def test_domain_level_top_vs_slot():
    space = make_space([
        ("A0", on_circle(10), "10", "11"),
        ("A1", on_circle(70), "10", "12"),            # 같은 top, 다른 slot
        ("B1", on_circle(50, tilt_deg=20), "20", "21"),
    ])
    slot = navigate(Q, G, space, pool_of(space), quiet(max_steps=2, lam0=1.0, domain_level="slot"))
    top = navigate(Q, G, space, pool_of(space), quiet(max_steps=2, lam0=1.0, domain_level="top"))
    assert slot.home_domain == "10/11" and top.home_domain == "10"
    assert slot.steps[0].explore == 1.0
    assert top.steps[0].title == "B1"


def test_step_components_add_up_to_total():
    space = explore_space()
    p = NavParams(w_dir=1.3, w_prog=0.7, w_sieve=0.9, lam0=0.6, arrive_angle_deg=1.0, max_steps=3)
    res = navigate(Q, G, space, {n: 0.4 for n in space.paths}, p)
    for s in res.steps:
        expect = 1.3 * s.dir_cos + 0.7 * s.progress + 0.9 * s.sieve + s.lam * s.explore
        assert s.total == pytest.approx(expect)
        assert s.sieve == pytest.approx(0.4)


def test_sieve_score_breaks_ties():
    space = make_space([("good", on_circle(60), "10", "11"), ("bad", on_circle(60, 0.001), "10", "11"),
                        ("far", on_circle(5), "10", "11")])
    pool = {"good.md": 1.0, "bad.md": 0.0, "far.md": 0.0}
    res = navigate(Q, G, space, pool, quiet(max_steps=1, w_sieve=1.0))
    assert res.steps[0].title == "good"


def test_alternatives_are_listed_and_exclude_chosen():
    space = explore_space()
    res = navigate(Q, G, space, pool_of(space), quiet(max_steps=1, n_alternatives=2))
    alts = [n for n, _ in res.steps[0].alternatives]
    assert len(alts) == 2 and res.steps[0].title not in alts


# ---------------------------------------------------------------- 재현성 / 확률적 선택
def test_deterministic_same_params_same_path():
    space = explore_space()
    a = navigate(Q, G, space, pool_of(space), NavParams(max_steps=3, arrive_angle_deg=1.0))
    b = navigate(Q, G, space, pool_of(space), NavParams(max_steps=3, arrive_angle_deg=1.0))
    assert [s.title for s in a.steps] == [s.title for s in b.steps]
    assert [s.total for s in a.steps] == [s.total for s in b.steps]


def test_sampling_reproducible_by_seed_and_varies_across_seeds():
    rng = np.random.default_rng(1)
    entries = [(f"n{i}", normalize(rng.standard_normal(D)), "10", f"1{i % 3}") for i in range(10)]
    space = make_space(entries)
    # q가 매번 달라지지 않도록 고정
    q, g = normalize(np.random.default_rng(2).standard_normal(D)), normalize(np.ones(D))
    def path(seed):
        p = NavParams(max_steps=3, sample_temp=50.0, seed=seed, arrive_angle_deg=0.0, lam0=0.3)
        return tuple(s.title for s in navigate(q, g, space, pool_of(space), p).steps)
    assert path(3) == path(3)
    assert len({path(s) for s in range(12)}) > 1
    p0 = NavParams(max_steps=3, sample_temp=0.0, arrive_angle_deg=0.0, lam0=0.3)
    assert tuple(s.title for s in navigate(q, g, space, pool_of(space), p0).steps) == tuple(
        s.title for s in navigate(q, g, space, pool_of(space), p0).steps)


def test_last_step_is_greedy_even_with_sampling():
    space = explore_space()
    sampled = navigate(Q, G, space, pool_of(space), quiet(max_steps=1, sample_temp=100.0, seed=5))
    greedy = navigate(Q, G, space, pool_of(space), quiet(max_steps=1))
    assert sampled.steps[0].title == greedy.steps[0].title        # 마지막(=유일한) 스텝은 온도 0


# ---------------------------------------------------------------- 부분 이동 (slerp)
def test_step_fraction_moves_partway():
    space = make_space([("n80", on_circle(80), "10", "11")])
    full = navigate(Q, G, space, pool_of(space), quiet(max_steps=1, step_fraction=1.0))
    half = navigate(Q, G, space, pool_of(space), quiet(max_steps=1, step_fraction=0.5))
    assert full.steps[0].gain_deg == pytest.approx(80.0)
    assert half.steps[0].gain_deg == pytest.approx(40.0)          # 0도 -> 80도 구간의 절반 = 40도 지점
    assert half.final_angle_deg == pytest.approx(50.0)


# ---------------------------------------------------------------- 노트 공간 / Searcher 연동
def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def searcher(tmp_path):
    v = tmp_path / "vault"
    spec = {"10. G/11 A/alpha": 2, "10. G/12 B/beta": 1, "00. C/03 Inbox/gamma": 1, "00. C/delta": 1}
    for rel, _ in spec.items():
        name = rel.split("/")[-1]
        write(v, rel + ".md", f"# {name}\n" + f"{name} 노트의 고유한 내용입니다. " * 25)
    notes = load_vault(Config(vault_path=v, exclude_folders=[])).notes
    emb = HashEmbedder()
    build_index(notes, emb, ChunkParams(300, 40, 30), tmp_path / "idx")
    return Searcher(tmp_path / "idx", emb)


def test_build_note_space(searcher):
    space = build_note_space(searcher)
    assert space.paths == sorted(space.paths) and len(space.paths) == 4
    assert np.allclose(np.linalg.norm(space.vectors, axis=1), 1.0)
    i = space.index["10. G/11 A/alpha.md"]
    assert space.domain(i, "top") == "10" and space.domain(i, "slot") == "10/11"
    j = space.index["00. C/delta.md"]                       # 슬롯 폴더가 없는 노트
    assert space.domain(j, "slot") == "00"


def test_embed_query_unit_and_consistent_with_score_all(searcher):
    q = searcher.embed_query("아무 질문")
    assert q.shape == (searcher.vectors.shape[1],) and np.linalg.norm(q) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(searcher.score_all("아무 질문"), searcher.space_vectors @ q, atol=1e-6)


def test_centered_space_vectors_still_unit(searcher, tmp_path):
    cen = Searcher(tmp_path / "idx", searcher.embedder, center=True)
    assert np.allclose(np.linalg.norm(build_note_space(cen).vectors, axis=1), 1.0)


class RouterChat:
    model_name = "fake-router"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, json_mode=False):
        self.calls += 1
        if "질문을 분석" in messages[0]["content"]:
            return json.dumps({"core_metric": {"name": "관련성", "description": "x"},
                               "metrics": [{"name": "관련성"}, {"name": "구체성"}, {"name": "활용성"}]})
        return json.dumps({"scores": {"관련성": 6, "구체성": 6, "활용성": 6}, "reason": "r"})


def test_run_navigation_without_llm(searcher):
    res, sieve_res = run_navigation("질문입니다", "목표 조건입니다", searcher,
                                    NavParams(max_steps=3, arrive_angle_deg=0.0), llm=None, n_pool=10)
    assert sieve_res is None and res.pool_size == 4 and 1 <= len(res.steps) <= 3
    assert all(s.sieve == 0.0 for s in res.steps)
    assert len({s.note_path for s in res.steps}) == len(res.steps)


def test_run_navigation_with_llm_uses_sieve_scores(searcher, tmp_path):
    llm = RouterChat()
    res, sieve_res = run_navigation("질문입니다", "목표 조건입니다", searcher,
                                    NavParams(max_steps=2, arrive_angle_deg=0.0), llm=llm,
                                    cache=JsonCache(tmp_path / "c.jsonl"), n_pool=10)
    assert sieve_res is not None and llm.calls == 1 + 4         # 지표 1 + 노트 4
    assert all(s.sieve == pytest.approx(0.6) for s in res.steps)
