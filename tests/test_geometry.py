from pathlib import Path

import numpy as np
import pytest

from dtwin.chunker import ChunkParams
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.geometry import (
    angle, angle_gain, center_vectors, exp_map, hubness_report, k_occurrence,
    navigation_cosines, nearest_neighbor_cosine, normalize, pair_cosine_stats,
    project_tangent, skewness, slerp, tangent_cosines, tangent_toward,
)
from dtwin.index import build_index
from dtwin.search import Searcher
from dtwin.vault import load_vault


def unit(rng, d=16, n=None):
    x = rng.standard_normal(d if n is None else (n, d))
    return normalize(x)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


# ---------------------------------------------------------------- 기본 연산
def test_normalize_and_zero_vector():
    assert np.allclose(np.linalg.norm(normalize(np.array([[3.0, 4.0]])), axis=1), 1.0)
    assert np.allclose(normalize(np.zeros(3)), 0.0)


def test_angle_values_and_clipping():
    assert angle(np.array([1.0, 0, 0]), np.array([0, 1.0, 0])) == pytest.approx(np.pi / 2)
    assert angle(np.array([1.0, 0, 0]), np.array([1.0000000001, 0, 0])) == 0.0   # 수치 오차로 acos 범위를 넘어도 안전
    assert angle(np.array([1.0, 0, 0]), np.array([-1.0, 0, 0])) == pytest.approx(np.pi)


def test_project_tangent_is_orthogonal(rng):
    p, V = unit(rng), rng.standard_normal((20, 16))
    assert np.allclose(project_tangent(V, p) @ p, 0.0, atol=1e-12)
    assert np.allclose(project_tangent(V[0], p) @ p, 0.0, atol=1e-12)


# ---------------------------------------------------------------- 접선 / 이동
def test_tangent_is_unit_and_orthogonal(rng):
    p, g = unit(rng), unit(rng)
    t = tangent_toward(p, g)
    assert np.linalg.norm(t) == pytest.approx(1.0)
    assert abs(t @ p) < 1e-12


def test_exp_map_along_tangent_reaches_goal(rng):
    """핵심 성질: p에서 t 방향으로 angle(p,g)만큼 이동하면 정확히 g에 도착한다."""
    for _ in range(20):
        p, g = unit(rng, 32), unit(rng, 32)
        t = tangent_toward(p, g)
        out = exp_map(p, t, angle(p, g))
        assert np.allclose(out, g, atol=1e-9)
        assert np.linalg.norm(out) == pytest.approx(1.0)


def test_tangent_degenerate_cases_return_none(rng):
    p = unit(rng)
    assert tangent_toward(p, p) is None
    assert tangent_toward(p, -p) is None
    assert np.all(navigation_cosines(unit(rng, n=5), p, p) == 0.0)


# ---------------------------------------------------------------- 나침반
def test_tangent_cosines_known_3d_example():
    p, g = np.array([0, 0, 1.0]), np.array([1.0, 0, 0])
    t = tangent_toward(p, g)
    assert np.allclose(t, [1, 0, 0])
    s = np.sqrt(0.5)
    V = np.array([
        [s, 0, s],        # 목표 쪽으로 45도 -> 접선 투영이 t와 같은 방향
        [0, 1.0, 0],      # t에 수직
        [-s, 0, s],       # 목표 반대쪽
        [0, 0, 1.0],      # p 자신 -> 방향 없음
        [0, 0, -1.0],     # p의 정반대 -> 방향 없음
    ])
    assert np.allclose(tangent_cosines(V, p, t), [1.0, 0.0, -1.0, 0.0, 0.0], atol=1e-9)


def test_tangent_cosines_matches_bruteforce(rng):
    p, g, V = unit(rng, 24), unit(rng, 24), unit(rng, 24, n=200)
    t = tangent_toward(p, g)
    fast = tangent_cosines(V, p, t)
    brute = []
    for v in V:
        vp = v - (v @ p) * p
        brute.append((vp @ t) / np.linalg.norm(vp))
    assert np.allclose(fast, brute, atol=1e-9)


def test_goal_direction_scores_one_and_opposite_minus_one(rng):
    p, g = unit(rng, 24), unit(rng, 24)
    cos = navigation_cosines(np.stack([g, -g]), p, g)
    assert cos[0] == pytest.approx(1.0) and cos[1] == pytest.approx(-1.0)


def test_candidate_with_highest_cosine_moves_closer_in_expectation(rng):
    """나침반 값이 큰 후보로 '조금' 이동하면 목표와의 각도가 줄어든다."""
    p, g, V = unit(rng, 32), unit(rng, 32), unit(rng, 32, n=100)
    cos = navigation_cosines(V, p, g)
    best = V[np.argmax(cos)]
    step = slerp(p, best, 0.05)
    assert angle_gain(p, step, g) > 0


def test_float32_inputs_are_handled(rng):
    p, g = unit(rng).astype(np.float32), unit(rng).astype(np.float32)
    V = unit(rng, n=10).astype(np.float32)
    cos = navigation_cosines(V, p, g)
    assert cos.dtype == np.float64 and np.all(np.abs(cos) <= 1.0)


# ---------------------------------------------------------------- slerp / gain
def test_slerp_endpoints_and_midpoint():
    a, b = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    assert np.allclose(slerp(a, b, 0), a) and np.allclose(slerp(a, b, 1), b)
    assert np.allclose(slerp(a, b, 0.5), [np.sqrt(0.5), np.sqrt(0.5), 0])
    assert np.linalg.norm(slerp(a, b, 0.3)) == pytest.approx(1.0)


def test_slerp_nearly_identical_and_antipodal():
    a = np.array([1.0, 0, 0])
    assert np.allclose(slerp(a, a, 0.5), a)
    with pytest.raises(ValueError):
        slerp(a, -a, 0.5)


def test_angle_gain_sign():
    g = np.array([1.0, 0, 0])
    far, near = normalize(np.array([1.0, 1.0, 0])), normalize(np.array([1.0, 0.2, 0]))
    assert angle_gain(far, near, g) > 0 > angle_gain(near, far, g)


# ---------------------------------------------------------------- centering
def test_centering_removes_common_component(rng):
    common = unit(rng, 64)
    V = normalize(3.0 * common + unit(rng, 64, n=300))           # 모두 공통 성분 방향으로 쏠린 벡터
    groups = np.arange(300)
    raw = pair_cosine_stats(V, groups)
    cen = pair_cosine_stats(center_vectors(V, dtype=np.float64), groups)
    assert raw["mean"] > 0.6 and abs(cen["mean"]) < 0.1
    assert cen["mean_angle_deg"] > raw["mean_angle_deg"]
    out = center_vectors(V)
    assert out.dtype == np.float32 and np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)


# ---------------------------------------------------------------- 진단 통계
def test_skewness_basic():
    assert skewness(np.array([1, 2, 3, 4, 5])) == pytest.approx(0.0)
    assert skewness(np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 50])) > 2
    assert skewness(np.ones(5)) == 0.0


def test_k_occurrence_counts_and_group_mask(rng):
    V = unit(rng, 16, n=40)
    groups = np.repeat(np.arange(10), 4)
    counts = k_occurrence(V, groups, k=3)
    assert counts.sum() == 40 * 3
    # 같은 노트 이웃은 세지 않는다: 한 그룹만 있으면 이웃이 없다
    assert k_occurrence(V, np.zeros(40, dtype=int), k=3).sum() == 0


def test_pair_stats_only_cross_group_pairs():
    A, B = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    V = np.stack([A, A, A, B, B, B])
    groups = np.array([0, 0, 0, 1, 1, 1])
    assert pair_cosine_stats(V, groups, n_pairs=2000)["mean"] == pytest.approx(0.0)   # 같은 그룹 쌍(cos=1)은 제외
    assert nearest_neighbor_cosine(V, groups) == pytest.approx(0.0)


def test_hubness_report_fields(rng):
    V = unit(rng, 16, n=60)
    rep = hubness_report(V, np.arange(60), k=5)
    assert set(rep) == {"skew", "max_k_occurrence", "anti_hub_frac"}
    assert 0.0 <= rep["anti_hub_frac"] <= 1.0 and rep["max_k_occurrence"] >= 5


# ---------------------------------------------------------------- Searcher 연동
def test_searcher_center_option(tmp_path: Path):
    v, idx = tmp_path / "vault", tmp_path / "idx"
    for name in ("a", "b", "c"):
        f = v / f"10. G/11 X/{name}.md"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(f"# {name}\n" + f"{name} 노트의 서로 다른 내용입니다. " * 20, encoding="utf-8")
    notes = load_vault(Config(vault_path=v, exclude_folders=[])).notes
    emb = HashEmbedder()
    build_index(notes, emb, ChunkParams(300, 40, 30), idx)
    plain, cen = Searcher(idx, emb), Searcher(idx, emb, center=True)
    target = plain.chunks[1]["embed_text"]
    assert plain.search(target, k=1)[0].chunk["chunk_id"] == cen.search(target, k=1)[0].chunk["chunk_id"]
    assert cen.search(target, k=1)[0].score == pytest.approx(1.0, abs=1e-4)
    assert cen.vectors.shape == plain.vectors.shape
