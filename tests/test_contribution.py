import math

import numpy as np
import pytest

from dtwin.contribution import compute_contribution
from dtwin.geometry import normalize
from dtwin.navigation import NavResult, NoteSpace, StepLog

D = 6


def on_circle(deg: float) -> np.ndarray:
    a = math.radians(deg)
    v = np.zeros(D)
    v[0], v[1] = math.cos(a), math.sin(a)
    return v


def make_space(entries) -> NoteSpace:
    return NoteSpace(
        paths=[f"{e[0]}.md" for e in entries],
        titles=[e[0] for e in entries],
        tops=["10" for _ in entries],
        slots=["11" for _ in entries],
        vectors=np.stack([normalize(e[1]) for e in entries]),
    )


def step(title, phase="수렴", **kw) -> StepLog:
    base = dict(
        step=1, phase=phase, note_path=f"{title}.md", title=title, domain="10/11",
        dir_cos=0.0, progress=0.0, sieve=0.0, explore=0.0, lam=0.0, total=0.0,
        angle_before_deg=0.0, angle_after_deg=0.0, gain_deg=0.0,
    )
    base.update(kw)
    return StepLog(**base)


def result_with(q_vec, g_vec, steps) -> NavResult:
    r = NavResult(start_angle_deg=0.0, final_angle_deg=0.0, home_domain=None, pool_size=0, stop_reason="x")
    r.q_vec, r.g_vec = q_vec, g_vec
    r.steps = steps
    return r


# q=0도, g=90도. 경로: 노트A(30도) -> 노트B(70도) -> 노트C(60도, 우회) -> 노트D(90도)
def test_gain_and_pct_match_hand_calc():
    space = make_space([("A", on_circle(30)), ("B", on_circle(70)), ("C", on_circle(60)), ("D", on_circle(90))])
    q, g = on_circle(0), on_circle(90)
    steps = [step("A", phase="탐험"), step("B", phase="탐험"), step("C", phase="수렴"), step("D", phase="수렴")]
    res = result_with(q, g, steps)
    c = compute_contribution(space, res)

    # 손계산: 각도(0,90 기준) q=90, A=60, B=20, C=30, D=0
    assert c.start_angle_deg == pytest.approx(90.0, abs=1e-6)
    assert c.final_angle_deg == pytest.approx(0.0, abs=1e-6)
    gains = [r.gain_deg for r in c.rows]
    assert gains[0] == pytest.approx(30.0, abs=1e-6)   # 90->60
    assert gains[1] == pytest.approx(40.0, abs=1e-6)   # 60->20
    assert gains[2] == pytest.approx(-10.0, abs=1e-6)  # 20->30 (우회)
    assert gains[3] == pytest.approx(30.0, abs=1e-6)   # 30->0

    total_positive = 30 + 40 + 30
    assert c.rows[0].pct == pytest.approx(100 * 30 / total_positive)
    assert c.rows[1].pct == pytest.approx(100 * 40 / total_positive)
    assert c.rows[2].pct == pytest.approx(0.0)
    assert c.rows[2].label == "우회"
    assert c.rows[3].pct == pytest.approx(100 * 30 / total_positive)
    assert sum(r.pct for r in c.rows) == pytest.approx(100.0)
    assert not c.no_positive_gain


def test_all_non_positive_gain_flagged_and_zero_pct():
    space = make_space([("A", on_circle(-10)), ("B", on_circle(-40))])  # g와 반대 방향으로만 이동
    q, g = on_circle(0), on_circle(90)
    steps = [step("A"), step("B")]
    res = result_with(q, g, steps)
    c = compute_contribution(space, res)
    assert c.no_positive_gain
    assert all(r.pct == 0.0 for r in c.rows)
    assert all(r.label == "우회" for r in c.rows)


def test_single_note_path():
    space = make_space([("A", on_circle(45))])
    q, g = on_circle(0), on_circle(90)
    res = result_with(q, g, [step("A")])
    c = compute_contribution(space, res)
    assert len(c.rows) == 1 and c.rows[0].pct == pytest.approx(100.0)
    assert c.rows[0].alignment == pytest.approx(math.cos(math.radians(45)), abs=1e-6)


def test_empty_steps_returns_empty_result():
    space = make_space([("A", on_circle(45))])
    res = result_with(on_circle(0), on_circle(90), [])
    c = compute_contribution(space, res)
    assert c.rows == [] and not c.no_positive_gain and c.total_gain_deg == 0.0


def test_missing_q_or_g_vec_returns_empty():
    space = make_space([("A", on_circle(45))])
    res = NavResult(start_angle_deg=0.0, final_angle_deg=0.0, home_domain=None, pool_size=0, stop_reason="x")
    res.steps = [step("A")]
    c = compute_contribution(space, res)
    assert c.rows == []


def test_v1_style_g_ref_is_synthesized_goal():
    """voyage(V1)는 g_vec에 합성 목표 g*가 들어온다고 가정 — 그 값 기준으로 그대로 계산되는지 확인."""
    space = make_space([("A", on_circle(20)), ("B", on_circle(50))])
    q = on_circle(0)
    g_star = on_circle(55)     # 예: 탐험 결과로 합성된 g*
    res = result_with(q, g_star, [step("A", phase="탐험"), step("B", phase="수렴")])
    c = compute_contribution(space, res)
    assert c.start_angle_deg == pytest.approx(55.0, abs=1e-6)
    assert c.final_angle_deg == pytest.approx(5.0, abs=1e-6)
    assert c.rows[0].gain_deg == pytest.approx(20.0, abs=1e-6)   # 55->35
    assert c.rows[1].gain_deg == pytest.approx(30.0, abs=1e-6)   # 35->5
