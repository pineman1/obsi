"""8단계: 나침반 기여도.

항해 결과(NavResult)의 위치열 q -> 노트1 -> 노트2 -> ... -> 노트n 을 따라가면서,
각 스텝이 기준 목표 g_ref(navigate면 g, voyage면 합성 목표 g*)까지의 각도를 얼마나 줄였는지를 센다.

gain_i(도) = angle(이전 위치, g_ref) - angle(현재 위치, g_ref)   (양수 = 가까워짐)
pct_i      = 100 * max(gain_i, 0) / sum_j max(gain_j, 0)         (전부 0 이하면 전부 0% + 플래그)

step_fraction(부분 이동)과 무관하게, 기여도 계산에서는 각 스텝에서 '그 노트로 점프'한 것으로 본다
(NoteSpace에서 note_path로 벡터를 다시 조회하므로 실제 알고리즘이 slerp로 일부만 이동했어도
위치열 자체는 노트 벡터 그대로 사용한다).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import angle, normalize
from .navigation import DEG, NavResult, NoteSpace


@dataclass
class ContributionRow:
    title: str
    phase: str
    gain_deg: float
    pct: float
    alignment: float       # cos(노트, g_ref) = g_ref와 얼마나 정렬되어 있는가
    label: str = ""         # gain_deg <= 0 이면 "우회"


@dataclass
class ContributionResult:
    rows: list[ContributionRow] = field(default_factory=list)
    start_angle_deg: float = 0.0
    final_angle_deg: float = 0.0
    total_gain_deg: float = 0.0
    no_positive_gain: bool = False


def compute_contribution(space: NoteSpace, result: NavResult) -> ContributionResult:
    """result.q_vec/g_vec과 space에서 경로 노트 벡터를 조회해 기여도를 계산한다.

    result.steps가 비어 있거나 q_vec/g_vec이 없으면 빈 ContributionResult를 반환한다.
    """
    if not result.steps or result.q_vec is None or result.g_vec is None:
        return ContributionResult()

    g_ref = normalize(result.g_vec)
    positions = [normalize(result.q_vec)]
    for s in result.steps:
        i = space.index.get(s.note_path)
        positions.append(space.vectors[i] if i is not None else positions[-1])

    angles_deg = [angle(p, g_ref) * DEG for p in positions]
    gains = [angles_deg[i] - angles_deg[i + 1] for i in range(len(result.steps))]
    positive_sum = sum(max(g, 0.0) for g in gains)
    no_positive = positive_sum <= 1e-12

    rows = []
    for s, gain, pos in zip(result.steps, gains, positions[1:]):
        pct = 0.0 if no_positive else 100.0 * max(gain, 0.0) / positive_sum
        rows.append(
            ContributionRow(
                title=s.title, phase=s.phase, gain_deg=gain, pct=pct,
                alignment=float(np.dot(pos, g_ref)),
                label="우회" if gain <= 0 else "",
            )
        )

    return ContributionResult(
        rows=rows, start_angle_deg=angles_deg[0], final_angle_deg=angles_deg[-1],
        total_gain_deg=angles_deg[0] - angles_deg[-1], no_positive_gain=no_positive,
    )
