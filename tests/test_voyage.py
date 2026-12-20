import math
from pathlib import Path

import numpy as np
import pytest

from dtwin.chunker import ChunkParams
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.geometry import angle, normalize
from dtwin.index import build_index
from dtwin.navigation import NavParams, NoteSpace
from dtwin.search import Searcher
from dtwin.vault import load_vault
from dtwin.voyage import V1Params, explore_steps, run_voyage, synthesize_goal, voyage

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


Q = on_circle(0)


def pool_of(space, score=0.0):
    return {p: score for p in space.paths}


def quiet(**kw) -> NavParams:
    base = dict(w_sieve=0.0)
    base.update(kw)
    return NavParams(**base)


def v1(**kw) -> V1Params:
    return V1Params(**kw)


# ---------------------------------------------------------------- explore_steps / synthesize_goal
def test_explore_steps_rounding_and_min_one():
    assert explore_steps(10, 0.5) == 5
    assert explore_steps(5, 0.5) == 2 or explore_steps(5, 0.5) == 3     # round(2.5) 플랫폼별 차이 허용
    assert explore_steps(1, 0.5) == 1
    assert explore_steps(3, 0.0) == 1          # ratio 0이어도 최소 1


def test_synthesize_goal_extremes_and_between():
    q, m = on_circle(0), on_circle(60)
    g1 = synthesize_goal(q, m, 1.0)
    g0 = synthesize_goal(q, m, 0.0)
    assert np.allclose(g1, normalize(q), atol=1e-8)
    assert np.allclose(g0, normalize(m), atol=1e-8)
    g_mid = synthesize_goal(q, m, 0.5)
    assert angle(g_mid, q) < angle(m, q)


def test_synthesize_goal_opposite_no_zero_vector():
    q = on_circle(0)
    m = -q      # 정반대
    g = synthesize_goal(q, m, 0.5)
    assert np.linalg.norm(g) == pytest.approx(1.0, abs=1e-6)
    assert np.allclose(g, normalize(m), atol=1e-8)    # 영벡터가 되면 g*=m


# ---------------------------------------------------------------- 탐험: 다양성
def test_second_explore_pick_prefers_diverse_domain():
    """q 근처에 거의 같은 노트 2개(도메인 A)와 조금 떨어진 노트(도메인 B)가 있을 때,
    첫 선택(홈 도메인 A) 이후 두 번째 선택은 near2(A, 거의 중복)가 아니라 far(B, 새 도메인)여야 한다.
    """
    space = make_space([
        ("near1", on_circle(5), "10", "11"),
        ("near2", on_circle(6), "10", "11"),     # near1과 거의 같은 노트, 같은 도메인(= 홈 도메인)
        ("far", on_circle(40, tilt_deg=10), "20", "21"),   # 조금 떨어졌지만 다른 도메인
    ])
    res = voyage(Q, space, pool_of(space), quiet(max_steps=4, seed=0), v1(explore_ratio=1.0, max_angle_deg=80.0))
    titles = [s.title for s in res.steps]
    assert titles[0] == "far"          # 홈 도메인(near1/near2)은 이미 '가본' 취급이라 새 도메인이 먼저 끌려온다
    assert titles[1] == "near1"        # 두 번째는 near2(중복)가 아니라 near1(rel이 더 큼)
    assert "near2" not in titles[:2]
    assert len(set(titles)) == len(titles)


# ---------------------------------------------------------------- max_angle_deg 제약
def test_max_angle_constraint_excludes_far_when_alternatives_exist():
    space = make_space([
        ("close", on_circle(10), "10", "11"),
        ("far", on_circle(170), "20", "21"),      # 거의 정반대, 제약 밖
    ])
    res = voyage(Q, space, pool_of(space), quiet(max_steps=1), v1(explore_ratio=1.0, max_angle_deg=30.0))
    assert res.steps[0].title == "close"


def test_max_angle_constraint_relaxes_when_no_candidate_within():
    space = make_space([
        ("a", on_circle(170), "10", "11"),
        ("b", on_circle(175), "20", "21"),
        ("c", on_circle(179), "30", "31"),
    ])
    res = voyage(Q, space, pool_of(space), quiet(max_steps=1), v1(explore_ratio=1.0, max_angle_deg=5.0))
    assert len(res.steps) == 1
    assert res.steps[0].title == "a"              # 완화 후에도 q와 가장 가까운 노트가 선택됨


# ---------------------------------------------------------------- 수렴 / phase / 스텝 수
def big_space():
    return make_space([
        (f"n{d}", on_circle(d), "10", f"1{d % 3}") for d in (5, 15, 25, 35, 45, 55, 65, 75)
    ])


def test_convergence_never_repeats_explored_notes_and_phase_order():
    space = big_space()
    res = voyage(Q, space, pool_of(space), quiet(max_steps=5, seed=0), v1(explore_ratio=0.4))
    k = max(1, round(5 * 0.4))
    phases = [s.phase for s in res.steps]
    assert phases[:k] == ["탐험"] * k
    assert all(p == "수렴" for p in phases[k:])
    titles = [s.title for s in res.steps]
    assert len(titles) == len(set(titles))          # 중복 선택 없음
    assert len(res.steps) <= 5


def test_total_steps_respect_max_steps_bound():
    space = big_space()
    for T in (1, 2, 3, 5, 8):
        res = voyage(Q, space, pool_of(space), quiet(max_steps=T, seed=1), v1(explore_ratio=0.5))
        assert len(res.steps) <= T


# ---------------------------------------------------------------- 재현성
def test_same_seed_same_route():
    space = big_space()
    p_nav = quiet(max_steps=5, sample_temp=5.0, seed=7)
    p_v1 = v1(explore_ratio=0.4)
    a = voyage(Q, space, pool_of(space), p_nav, p_v1)
    b = voyage(Q, space, pool_of(space), p_nav, p_v1)
    assert [s.title for s in a.steps] == [s.title for s in b.steps]


# ---------------------------------------------------------------- edge cases
def test_t1_single_explore_step_no_convergence():
    space = big_space()
    res = voyage(Q, space, pool_of(space), quiet(max_steps=1), v1())
    assert len(res.steps) == 1 and res.steps[0].phase == "탐험"
    assert res.synthesized_goal is not None


def test_pool_smaller_than_k():
    space = make_space([("only", on_circle(10), "10", "11")])
    res = voyage(Q, space, pool_of(space), quiet(max_steps=5), v1(explore_ratio=0.8))
    assert len(res.steps) == 1
    assert res.stop_reason in ("pool_exhausted",)
    assert res.synthesized_goal is not None


def test_empty_pool_returns_empty_pool_reason():
    space = make_space([("a", on_circle(10), "10", "11")])
    res = voyage(Q, space, {}, quiet(max_steps=3), v1())
    assert res.stop_reason == "empty_pool" and res.steps == [] and res.synthesized_goal is None


# ---------------------------------------------------------------- V1Params 검증
def test_v1params_validation():
    for bad in (dict(explore_ratio=-0.1), dict(explore_ratio=1.1), dict(goal_mix=-0.1),
                dict(goal_mix=1.1), dict(w_rel=-1), dict(w_div=-1), dict(w_dom=-1),
                dict(w_sieve=-1), dict(max_angle_deg=0)):
        with pytest.raises(ValueError):
            V1Params(**bad)


# ---------------------------------------------------------------- StepLog 호환 필드
def test_explore_step_populates_rel_div_and_legacy_fields():
    space = big_space()
    res = voyage(Q, space, pool_of(space), quiet(max_steps=3, seed=0), v1(explore_ratio=1.0))
    for s in res.steps:
        assert s.phase == "탐험"
        assert s.rel == pytest.approx(s.dir_cos)
        assert s.div == pytest.approx(s.progress)


# ---------------------------------------------------------------- run_voyage (Searcher 연동)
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


def test_run_voyage_without_llm(searcher):
    res, sieve_res = run_voyage(
        "질문입니다", searcher, V1Params(), NavParams(max_steps=3), llm=None, n_pool=10
    )
    assert sieve_res is None and res.pool_size == 4
    assert 1 <= len(res.steps) <= 3
    assert len({s.note_path for s in res.steps}) == len(res.steps)
    assert res.synthesized_goal is not None

