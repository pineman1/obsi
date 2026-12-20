"""7단계: Version 1 항해 (대항해 시대 — 목적지 없이 질문만).

Version 2(`navigation.py`)는 출발 q와 목표 g가 둘 다 주어졌을 때 그 사이를 항해한다.
Version 1은 목적지가 없다: 질문 q 하나만 가지고

  1) 탐험 단계 (p = q에 고정): 서로 다른 방향의 노트를 의도적으로 모아 '징검다리'를 만들고
  2) 합성 목표: 모은 노트들의 평균 방향 m과 질문 q를 섞어 잠정 목적지 g* = normalize(goal_mix*q + (1-goal_mix)*m)를 만들고
  3) 수렴 단계: 마지막 탐험 지점에서 g*로 `navigate()`를 재사용해 항해한다 (lam0=0, 탐험 없음).

탐험 스텝 점수:
    score(v) = w_rel*rel(v) + w_div*div(v) + w_dom*dom(v) + w_sieve*sieve(v)
    rel(v) = cos(v, q)                           얼마나 질문과 관련 있는가
    div(v) = 1 - max(cos(v, w) for w in chosen)  이미 고른 노트들과 얼마나 다른가 (첫 스텝은 1.0)
    dom(v) = 처음 가는 도메인 1.0 / 이미 가본 도메인인데 현재와 다르면 revisit_bonus / 같으면 0.0
    sieve(v) = 2차 채점 종합/10 (없으면 0)

후보는 angle(v, q) <= max_angle_deg인 노트로 제한한다 (너무 엉뚱한 노트는 배제).
제약을 만족하는 후보가 하나도 없으면, 그 스텝의 미방문 후보 전체 중 q와 가장 가까운 상위 20%(최소 1개)로 완화한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from .geometry import angle, normalize
from .navigation import (
    DEG, NavParams, NavResult, NoteSpace, STOP_REASONS_KO, StepLog, build_note_space, navigate,
)
from .search import Searcher
from .sieve import JSONChat, JsonCache, SieveResult, run_sieve, stage1_candidates

RELAX_FRACTION = 0.2  # max_angle_deg 제약을 만족하는 후보가 없을 때 완화할 비율(q와 가까운 상위 20%)


# ---------------------------------------------------------------- 파라미터
@dataclass
class V1Params:
    explore_ratio: float = 0.5
    w_rel: float = 1.0
    w_div: float = 1.0
    w_dom: float = 0.5
    w_sieve: float = 0.5
    max_angle_deg: float = 78.0
    goal_mix: float = 0.5

    def __post_init__(self) -> None:
        if not 0.0 <= self.explore_ratio <= 1.0:
            raise ValueError("nav1_explore_ratio는 0~1 범위여야 합니다.")
        if not 0.0 <= self.goal_mix <= 1.0:
            raise ValueError("nav1_goal_mix는 0~1 범위여야 합니다.")
        if self.w_rel < 0 or self.w_div < 0 or self.w_dom < 0 or self.w_sieve < 0:
            raise ValueError("nav1_w_* 가중치는 0 이상이어야 합니다.")
        if self.max_angle_deg <= 0:
            raise ValueError("nav1_max_angle_deg는 0보다 커야 합니다.")

    @classmethod
    def from_config(cls, cfg) -> "V1Params":
        return cls(
            explore_ratio=cfg.nav1_explore_ratio, w_rel=cfg.nav1_w_rel, w_div=cfg.nav1_w_div,
            w_dom=cfg.nav1_w_dom, w_sieve=cfg.nav1_w_sieve, max_angle_deg=cfg.nav1_max_angle_deg,
            goal_mix=cfg.nav1_goal_mix,
        )


def explore_steps(total_steps: int, ratio: float) -> int:
    """탐험 스텝 수 k = round(T*ratio), 최소 1. T=1이면 무조건 1(탐험만, 수렴 없음)."""
    if total_steps <= 1:
        return 1
    return max(1, round(total_steps * ratio))


def synthesize_goal(q: np.ndarray, m: np.ndarray, goal_mix: float) -> np.ndarray:
    """g* = normalize(goal_mix*q + (1-goal_mix)*m). q와 m이 정반대라 영벡터가 되면 g*=m."""
    q, m = normalize(q), normalize(m)
    raw = goal_mix * q + (1.0 - goal_mix) * m
    if np.linalg.norm(raw) < 1e-9:
        return m.copy()
    return normalize(raw)


def _explore_temperature(t: int, k: int, sample_temp: float) -> float:
    """탐험 스텝의 샘플링 온도: 초반 sample_temp -> 탐험 마지막 스텝(t=k-1)에서 0."""
    if sample_temp <= 0:
        return 0.0
    u = t / (k - 1) if k > 1 else 1.0
    return sample_temp * max(0.0, 1.0 - u)


def _nearest_notes(
    space: NoteSpace, remaining_pool: dict[str, float], g: np.ndarray, n: int = 3
) -> list[tuple[str, float]]:
    """remaining_pool(방문하지 않은 풀 노트) 중 g와 가장 가까운 n개 (제목, 코사인)."""
    idx = [space.index[p] for p in remaining_pool if p in space.index]
    if not idx:
        return []
    cos = space.vectors[idx] @ normalize(g)
    order = np.argsort(-cos)[:n]
    return [(space.titles[idx[i]], float(cos[i])) for i in order]


# ---------------------------------------------------------------- 탐험 + 수렴
def voyage(
    q: np.ndarray,
    space: NoteSpace,
    pool: dict[str, float],
    nav_params: NavParams,
    v1params: V1Params,
) -> NavResult:
    """q 하나만 가지고 탐험한 뒤, 합성 목표 g*로 수렴한다. pool = {노트 경로: 2차 채점 점수(0~1)}."""
    q = normalize(q)
    rng = np.random.default_rng(nav_params.seed)
    pool_idx = sorted((space.index[p] for p in pool if p in space.index), key=lambda i: space.paths[i])
    sieve_of = {space.index[p]: float(s) for p, s in pool.items() if p in space.index}

    result = NavResult(
        start_angle_deg=0.0, final_angle_deg=0.0, home_domain=None,
        pool_size=len(pool_idx), stop_reason="max_steps",
        params={"nav": dict(nav_params.__dict__), "v1": dict(v1params.__dict__)},
    )
    result.q_vec = q
    if not pool_idx:
        result.stop_reason = "empty_pool"
        return result

    T = nav_params.max_steps
    k = min(explore_steps(T, v1params.explore_ratio), T)

    # 홈 도메인: 질문과 가장 가까운 후보 노트가 속한 도메인 (V2와 동일한 규칙)
    home = pool_idx[int(np.argmax(space.vectors[pool_idx] @ q))]
    cur_domain = space.domain(home, nav_params.domain_level)
    visited_domains = {cur_domain}
    result.home_domain = cur_domain

    visited: set[int] = set()
    chosen_vecs: list[np.ndarray] = []
    stop_reason = None

    for t in range(k):
        cand_all = [i for i in pool_idx if i not in visited]
        if not cand_all:
            stop_reason = "pool_exhausted"
            break

        V_all = space.vectors[cand_all]
        theta_q = np.arccos(np.clip(V_all @ q, -1.0, 1.0))
        max_rad = math.radians(v1params.max_angle_deg)
        within = np.where(theta_q <= max_rad)[0]
        if within.size > 0:
            cand = [cand_all[i] for i in within]
            theta_sel = theta_q[within]
        else:
            # 제약을 만족하는 후보가 없으면, q와 가장 가까운 상위 20%(최소 1개)로 완화
            n_relax = max(1, math.ceil(len(cand_all) * RELAX_FRACTION))
            order_by_q = np.argsort(theta_q)[:n_relax]
            cand = [cand_all[i] for i in order_by_q]
            theta_sel = theta_q[order_by_q]

        V = space.vectors[cand]
        rel = np.cos(theta_sel)
        if chosen_vecs:
            W = np.stack(chosen_vecs)
            div = 1.0 - (V @ W.T).max(axis=1)
        else:
            div = np.ones(len(cand))
        doms = [space.domain(i, nav_params.domain_level) for i in cand]
        dom = np.array([
            1.0 if d not in visited_domains else (nav_params.revisit_bonus if d != cur_domain else 0.0)
            for d in doms
        ])
        sieve = np.array([sieve_of[i] for i in cand])
        total = (
            v1params.w_rel * rel + v1params.w_div * div + v1params.w_dom * dom + v1params.w_sieve * sieve
        )

        order = sorted(range(len(cand)), key=lambda i: (-total[i], space.paths[cand[i]]))
        tau = _explore_temperature(t, k, nav_params.sample_temp)
        if tau > 0:
            w = np.exp((total - total.max()) / tau)
            sel = int(rng.choice(len(cand), p=w / w.sum()))
        else:
            sel = order[0]

        chosen = cand[sel]
        v = V[sel]
        result.steps.append(
            StepLog(
                step=t + 1, phase="탐험", note_path=space.paths[chosen], title=space.titles[chosen],
                domain=doms[sel], dir_cos=float(rel[sel]), progress=float(div[sel]), sieve=float(sieve[sel]),
                explore=float(dom[sel]), lam=float(v1params.w_dom), total=float(total[sel]),
                angle_before_deg=0.0, angle_after_deg=0.0, gain_deg=0.0,
                alternatives=[(space.titles[cand[j]], float(total[j])) for j in order if j != sel][
                    : nav_params.n_alternatives
                ],
                rel=float(rel[sel]), div=float(div[sel]),
            )
        )
        visited.add(chosen)
        chosen_vecs.append(v)
        cur_domain = doms[sel]
        visited_domains.add(cur_domain)

    # ---------------------------------------------------------- 합성 목표
    if chosen_vecs:
        m = normalize(np.stack(chosen_vecs).mean(axis=0))
        last_point = chosen_vecs[-1]
    else:
        m = q.copy()
        last_point = q.copy()
    g_star = synthesize_goal(q, m, v1params.goal_mix)
    result.start_angle_deg = angle(q, g_star) * DEG
    result.final_angle_deg = angle(last_point, g_star) * DEG
    result.g_vec = g_star

    remaining_pool = {space.paths[i]: sieve_of[i] for i in pool_idx if i not in visited}
    result.synthesized_goal = {
        "angle_q_g_deg": angle(q, g_star) * DEG,
        "nearest_notes": _nearest_notes(space, remaining_pool, g_star, n=3),
    }

    if stop_reason is not None:
        result.stop_reason = stop_reason
        return result

    remaining_steps = T - k
    if remaining_steps <= 0:
        result.stop_reason = "max_steps"
        return result
    if not remaining_pool:
        result.stop_reason = "pool_exhausted"
        return result

    converge_params = NavParams(**{**nav_params.__dict__, "max_steps": remaining_steps, "lam0": 0.0})
    conv = navigate(
        last_point, g_star, space, remaining_pool, converge_params,
        start=last_point, visited_init=set(visited), home_domain_init=cur_domain,
    )
    for s in conv.steps:
        s.step += k
    result.steps.extend(conv.steps)
    result.stop_reason = conv.stop_reason
    if conv.steps:
        result.final_angle_deg = conv.final_angle_deg
    return result


# ---------------------------------------------------------------- 전체 실행
def run_voyage(
    question: str,
    searcher: Searcher,
    v1params: V1Params,
    nav_params: NavParams,
    llm: Optional[JSONChat] = None,
    cache: Optional[JsonCache] = None,
    n_pool: int = 50,
    context_chars: int = 1500,
    max_retries: int = 2,
    progress: Optional[Callable[[int, int], None]] = None,
) -> tuple[NavResult, Optional[SieveResult]]:
    """질문만으로 후보 풀을 만들고(llm이 있으면 2차 채점까지), Version 1 항해를 한다.

    llm=None이면 임베딩만으로 풀을 만들고 sieve 항은 0 (빠른 모드). `run_navigation`과 같은 구조다.
    """
    space = build_note_space(searcher)
    q = searcher.embed_query(question)
    sieve_res: Optional[SieveResult] = None
    if llm is None:
        cands = stage1_candidates(question, searcher, n_pool, context_chars)
        pool = {c.note_path: 0.0 for c in cands}
    else:
        sieve_res = run_sieve(
            question, searcher, llm, cache or JsonCache(), n=n_pool,
            context_chars=context_chars, max_retries=max_retries, progress=progress,
        )
        pool = {s.candidate.note_path: (s.composite or 0.0) / 10.0 for s in sieve_res.scored if not s.failed}
    return voyage(q, space, pool, nav_params, v1params), sieve_res
