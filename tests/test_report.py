import math
from datetime import datetime

import numpy as np
import pytest

from dtwin.contribution import compute_contribution
from dtwin.geometry import normalize
from dtwin.insight import InsightResult, InsightSummary, SourceRef
from dtwin.navigation import NavResult, NoteSpace, StepLog
from dtwin.report import render_report, report_filename, save_report, slugify

D = 6


def on_circle(deg: float) -> np.ndarray:
    a = math.radians(deg)
    v = np.zeros(D)
    v[0], v[1] = math.cos(a), math.sin(a)
    return v


def make_space(entries) -> NoteSpace:
    degs = (30, 60, 90)
    return NoteSpace(
        paths=[f"{e}.md" for e in entries], titles=list(entries),
        tops=["10" for _ in entries], slots=["11" for _ in entries],
        vectors=np.stack([normalize(on_circle(d)) for d in degs[: len(entries)]]),
    )


def step(title, phase="수렴") -> StepLog:
    return StepLog(
        step=1, phase=phase, note_path=f"{title}.md", title=title, domain="10/11",
        dir_cos=0.0, progress=0.0, sieve=0.0, explore=0.0, lam=0.0, total=0.0,
        angle_before_deg=0.0, angle_after_deg=0.0, gain_deg=0.0,
    )


def make_result(steps, synthesized_goal=None) -> NavResult:
    r = NavResult(start_angle_deg=90.0, final_angle_deg=10.0, home_domain="10/11",
                  pool_size=5, stop_reason="arrived", synthesized_goal=synthesized_goal)
    r.q_vec, r.g_vec = on_circle(0), on_circle(90)
    r.steps = steps
    return r


def make_insight(text="핵심 키 문장 [1].", sources=None) -> InsightResult:
    sources = sources or [SourceRef(1, "A", "A.md", "발췌")]
    return InsightResult(
        text=text, raw_text=text, sentences=[], sources=sources,
        summary=InsightSummary(n_sentences=1, supported=1),
    )


def test_render_report_contains_route_contribution_key_and_sources():
    space = make_space(["A", "B", "C"])
    steps = [step("A", "탐험"), step("B", "수렴")]
    result = make_result(steps)
    contrib = compute_contribution(space, result)
    insight = make_insight()

    text = render_report("질문입니다", result, contrib, insight, mode="V2", goal="목표 조건")

    assert "질문입니다" in text and "목표 조건" in text
    assert "질문 → [탐험] A → [수렴] B → 목표" in text
    assert "기여도" in text and "핵심 키 문장" in text
    assert "출처" in text and "A.md" in text
    assert "| 노트 | 유형 | 이득(°) | 기여도(%) | 정렬도 |" in text
    # 기여도 합이 100%인지 (표의 값으로 역추적)
    pct_sum = sum(contrib_row.pct for contrib_row in contrib.rows)
    assert pct_sum == pytest.approx(100.0)


def test_render_report_v1_includes_synthesized_goal():
    space = make_space(["A", "B", "C"])
    steps = [step("A", "탐험")]
    sg = {"angle_q_g_deg": 42.0, "nearest_notes": [("C", 0.5)]}
    result = make_result(steps, synthesized_goal=sg)
    contrib = compute_contribution(space, result)
    insight = make_insight()

    text = render_report("질문", result, contrib, insight, mode="V1")
    assert "합성 목표" in text and "42.0°" in text and "C (0.50)" in text
    assert "질문 → [탐험] A → g*" in text


def test_render_report_empty_route_skips_key():
    space = make_space(["A", "B", "C"])
    result = make_result([])
    contrib = compute_contribution(space, result)
    text = render_report("질문", result, contrib, None, mode="V2", goal="목표")
    assert "이동한 노트가 없습니다" in text
    assert "핵심 키를 생성하지 않았습니다" in text


def test_render_report_no_key_option():
    space = make_space(["A", "B", "C"])
    result = make_result([step("A")])
    contrib = compute_contribution(space, result)
    text = render_report("질문", result, contrib, None, mode="V2", goal="목표")
    assert "핵심 키를 생성하지 않았습니다 (--no-key)" in text


# ---------------------------------------------------------------- 파일 저장
def test_slugify_keeps_korean_and_replaces_forbidden_chars():
    s = slugify('질문: "효율/발열/노이즈"는? 비교*기준<>|')
    assert ":" not in s and "/" not in s and "*" not in s and "<" not in s
    assert "효율" in s


def test_report_filename_format():
    now = datetime(2026, 12, 20, 9, 5)
    name = report_filename("LDO와 스위칭 레귤레이터는 언제 쓰는가?", now)
    assert name.startswith("20261220-0905_") and name.endswith(".md")


def test_save_report_writes_file_with_korean_slug(tmp_path):
    now = datetime(2026, 1, 2, 3, 4)
    path = save_report("내용입니다", "한글 질문 테스트", tmp_path / "reports", now)
    assert path.exists() and path.read_text(encoding="utf-8") == "내용입니다"
    assert path.name.startswith("20260102-0304_") and "한글" in path.name
