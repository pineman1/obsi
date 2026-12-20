"""6단계: Version 2 항해 (목적지 항해).

출발점 q(질문 벡터)에서 목표 방향 g(원하는 답의 조건 벡터)를 향해, 노트들을 징검다리로 삼아 구면 위를 이동한다.

매 스텝 t, 현재 위치 p에서 후보 노트 v의 점수:
    total(v) = w_dir  * dir(v)        나침반: v를 p의 접평면에 투영한 방향과 '목표 접선 t'의 코사인
             + w_prog * prog(v)       진전도: (angle(p,g) - angle(v,g)) / angle(p,g)   (노트로 점프했을 때 목표에 얼마나 가까워지나)
             + w_sieve* sieve(v)      2차 채점 종합점수 / 10  (LLM 평가, 없으면 0)
             + lam(t)  * explore(v)   탐험 보너스: 처음 가보는 도메인(폴더)일수록 큼

lam(t)는 초반에 크고(탐험) 후반에 0으로 줄어든다(탐욕적 수렴). 방문한 노트는 다시 고르지 않는다.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np

from .geometry import angle, normalize, slerp, tangent_cosines, tangent_toward
from .search import Searcher
from .sieve import JSONChat, JsonCache, SieveResult, run_sieve, stage1_candidates

DEG = 180.0 / math.pi
LAMBDA_MODES = ("linear", "exp", "none")
DOMAIN_LEVELS = ("top", "slot")

STOP_REASONS_KO = {
    "arrived": "목표 근처에 도착",
    "max_steps": "최대 스텝 도달",
    "pool_exhausted": "후보 노트 소진",
    "stalled": "수렴 단계에서 진전 없음",
    "empty_pool": "후보 노트 없음",
}


# ---------------------------------------------------------------- 파라미터
@dataclass
class NavParams:
    max_steps: int = 5
    w_dir: float = 1.0
    w_prog: float = 1.0
    w_sieve: float = 0.5
    lam0: float = 0.5
    lam_mode: str = "linear"
    lam_decay: float = 0.7
    domain_level: str = "slot"
    step_fraction: float = 1.0
    sample_temp: float = 0.0
    seed: int = 0
    arrive_angle_deg: float = 15.0
    patience: int = 2
    min_move_deg: float = 3.0
    n_alternatives: int = 3
    revisit_bonus: float = 0.5  # 탐험 보너스: 이미 가본 도메인이지만 현재와 다르면 이 값 (7단계 V1도 공유)

    def __post_init__(self) -> None:
        if self.max_steps < 1:
            raise ValueError("nav_max_steps는 1 이상이어야 합니다.")
        if self.lam_mode not in LAMBDA_MODES:
            raise ValueError(f"nav_lambda_mode는 {LAMBDA_MODES} 중 하나여야 합니다.")
        if self.domain_level not in DOMAIN_LEVELS:
            raise ValueError(f"nav_domain_level은 {DOMAIN_LEVELS} 중 하나여야 합니다.")
        if not 0.0 < self.step_fraction <= 1.0:
            raise ValueError("nav_step_fraction은 (0, 1] 범위여야 합니다.")
        if self.lam0 < 0 or self.sample_temp < 0 or self.patience < 1:
            raise ValueError("nav_lambda0/nav_sample_temperature는 0 이상, nav_patience는 1 이상이어야 합니다.")
        if self.revisit_bonus < 0:
            raise ValueError("nav_revisit_bonus는 0 이상이어야 합니다.")

    @classmethod
    def from_config(cls, cfg, max_steps: Optional[int] = None) -> "NavParams":
        return cls(
            max_steps=max_steps or cfg.nav_max_steps,
            w_dir=cfg.nav_w_dir, w_prog=cfg.nav_w_prog, w_sieve=cfg.nav_w_sieve,
            lam0=cfg.nav_lambda0, lam_mode=cfg.nav_lambda_mode, lam_decay=cfg.nav_lambda_decay,
            domain_level=cfg.nav_domain_level, step_fraction=cfg.nav_step_fraction,
            sample_temp=cfg.nav_sample_temperature, seed=cfg.nav_seed,
            arrive_angle_deg=cfg.nav_arrive_angle_deg, patience=cfg.nav_patience,
            min_move_deg=cfg.nav_min_move_deg, revisit_bonus=cfg.nav_revisit_bonus,
        )


def exploration_weight(t: int, total_steps: int, p: NavParams) -> float:
    """lam(t): 초반 크고 후반 0 (linear은 마지막 스텝에서 정확히 0)."""
    if p.lam_mode == "none" or p.lam0 <= 0:
        return 0.0
    if p.lam_mode == "linear":
        u = t / (total_steps - 1) if total_steps > 1 else 1.0
        return p.lam0 * max(0.0, 1.0 - u)
    return p.lam0 * math.exp(-p.lam_decay * t)


def sample_temperature(t: int, total_steps: int, p: NavParams) -> float:
    """선택 확률의 온도: 초반 sample_temp -> 마지막 스텝 0(탐욕적). 담금질(annealing)과 같은 감각."""
    if p.sample_temp <= 0:
        return 0.0
    u = t / (total_steps - 1) if total_steps > 1 else 1.0
    return p.sample_temp * max(0.0, 1.0 - u)


# ---------------------------------------------------------------- 노트 공간
@dataclass
class NoteSpace:
    paths: list[str]
    titles: list[str]
    tops: list[Optional[str]]
    slots: list[Optional[str]]
    vectors: np.ndarray                      # (N, D) float64, 행은 단위벡터
    index: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.index = {p: i for i, p in enumerate(self.paths)}

    def domain(self, i: int, level: str = "slot") -> str:
        top, slot = self.tops[i] or "?", self.slots[i]
        return top if level == "top" or not slot else f"{top}/{slot}"


def build_note_space(searcher: Searcher) -> NoteSpace:
    """노트 벡터 = 그 노트 청크 벡터(검색 공간, centering 반영)의 평균을 다시 정규화한 것."""
    by_note: dict[str, list[int]] = {}
    for i, c in enumerate(searcher.chunks):
        by_note.setdefault(c["note_path"], []).append(i)
    paths = sorted(by_note)
    cv = searcher.space_vectors.astype(np.float64)
    vecs = np.stack([normalize(cv[by_note[p]].mean(axis=0)) for p in paths]) if paths else np.zeros((0, 0))
    first = [searcher.chunks[by_note[p][0]] for p in paths]
    return NoteSpace(
        paths=paths,
        titles=[c["title"] for c in first],
        tops=[c.get("top_folder") for c in first],
        slots=[c.get("slot_folder") for c in first],
        vectors=vecs,
    )


# ---------------------------------------------------------------- 결과
@dataclass
class StepLog:
    step: int
    phase: str                  # "탐험" | "수렴"
    note_path: str
    title: str
    domain: str
    dir_cos: float
    progress: float
    sieve: float
    explore: float
    lam: float
    total: float
    angle_before_deg: float
    angle_after_deg: float
    gain_deg: float             # 목표까지 각도 감소량 (양수 = 가까워짐)
    alternatives: list[tuple[str, float]] = field(default_factory=list)
    rel: Optional[float] = None   # 7단계 V1 탐험 스텝: q와의 코사인 (탐험 스텝에서는 dir_cos와 같은 값)
    div: Optional[float] = None   # 7단계 V1 탐험 스텝: 이미 고른 노트들과의 다양성 (탐험 스텝에서는 progress와 같은 값)


@dataclass
class NavResult:
    start_angle_deg: float
    final_angle_deg: float
    home_domain: Optional[str]
    pool_size: int
    stop_reason: str
    steps: list[StepLog] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    synthesized_goal: Optional[dict] = None   # 7단계 V1: 탐험 결과로 합성한 목표 g* 정보
    q_vec: Optional[np.ndarray] = field(default=None, repr=False, compare=False)  # 8단계 기여도용
    g_vec: Optional[np.ndarray] = field(default=None, repr=False, compare=False)  # navigate=g, voyage=g*


# ---------------------------------------------------------------- 항해
def navigate(
    q: np.ndarray,
    g: np.ndarray,
    space: NoteSpace,
    pool: dict[str, float],
    params: NavParams,
    start: Optional[np.ndarray] = None,
    visited_init: Optional[set[int]] = None,
    home_domain_init: Optional[str] = None,
) -> NavResult:
    """q에서 g로 항해. pool = {노트 경로: 2차 채점 점수(0~1)} — 이동할 수 있는 후보 노트 집합.

    start/visited_init/home_domain_init은 7단계(V1 항해)가 탐험 뒤 수렴 단계를 이어 붙이기 위한 선택 인자다.
    모두 기본값(None)이면 기존 동작과 완전히 같다 (p0=q, 방문 이력 없음, 홈 도메인은 질문과 가장 가까운 후보).
    """
    q, g = normalize(q), normalize(g)
    rng = np.random.default_rng(params.seed)
    pool_idx = sorted((space.index[p] for p in pool if p in space.index), key=lambda i: space.paths[i])
    sieve_of = {space.index[p]: float(s) for p, s in pool.items() if p in space.index}
    result = NavResult(
        start_angle_deg=angle(q, g) * DEG, final_angle_deg=angle(q, g) * DEG,
        home_domain=None, pool_size=len(pool_idx), stop_reason="max_steps", params=asdict(params),
    )
    result.q_vec, result.g_vec = q, g
    if not pool_idx:
        result.stop_reason = "empty_pool"
        return result

    if home_domain_init is not None:
        cur_domain = home_domain_init
        visited_domains = {cur_domain}
    else:
        # '홈' 도메인: 질문과 가장 가까운 후보 노트가 속한 도메인 = 보통의 검색이 머무르는 곳
        home = pool_idx[int(np.argmax(space.vectors[pool_idx] @ q))]
        cur_domain = space.domain(home, params.domain_level)
        visited_domains = {cur_domain}
    result.home_domain = cur_domain

    min_sin = math.sin(math.radians(params.min_move_deg))
    T = params.max_steps
    p = normalize(start) if start is not None else q.copy()
    visited: set[int] = set(visited_init) if visited_init is not None else set()
    stall = 0

    for t in range(T):
        theta_p = angle(p, g)
        if theta_p * DEG <= params.arrive_angle_deg:
            result.stop_reason = "arrived"
            break
        cand = [i for i in pool_idx if i not in visited]
        if not cand:
            result.stop_reason = "pool_exhausted"
            break

        V = space.vectors[cand]
        tdir = tangent_toward(p, g)
        dir_c = tangent_cosines(V, p, tdir, min_sin=min_sin) if tdir is not None else np.zeros(len(cand))
        theta_v = np.arccos(np.clip(V @ g, -1.0, 1.0))
        prog = np.clip((theta_p - theta_v) / theta_p, -1.0, 1.0) if theta_p > 1e-9 else np.zeros(len(cand))
        sieve = np.array([sieve_of[i] for i in cand])
        doms = [space.domain(i, params.domain_level) for i in cand]
        explore = np.array([
            1.0 if d not in visited_domains else (params.revisit_bonus if d != cur_domain else 0.0)
            for d in doms
        ])
        lam = exploration_weight(t, T, params)
        total = params.w_dir * dir_c + params.w_prog * prog + params.w_sieve * sieve + lam * explore

        order = sorted(range(len(cand)), key=lambda k: (-total[k], space.paths[cand[k]]))
        tau = sample_temperature(t, T, params)
        if tau > 0:
            w = np.exp((total - total.max()) / tau)
            k = int(rng.choice(len(cand), p=w / w.sum()))
        else:
            k = order[0]

        v = V[k]
        if params.step_fraction >= 1.0:
            p_new = v.copy()
        else:
            try:
                p_new = slerp(p, v, params.step_fraction)
            except ValueError:
                p_new = v.copy()
        theta_after = angle(p_new, g)
        chosen = cand[k]
        phase = "탐험" if params.lam0 > 0 and lam >= 0.5 * params.lam0 else "수렴"
        result.steps.append(
            StepLog(
                step=t + 1, phase=phase, note_path=space.paths[chosen], title=space.titles[chosen],
                domain=doms[k], dir_cos=float(dir_c[k]), progress=float(prog[k]), sieve=float(sieve[k]),
                explore=float(explore[k]), lam=float(lam), total=float(total[k]),
                angle_before_deg=theta_p * DEG, angle_after_deg=theta_after * DEG,
                gain_deg=(theta_p - theta_after) * DEG,
                alternatives=[(space.titles[cand[j]], float(total[j])) for j in order if j != k][: params.n_alternatives],
            )
        )
        visited.add(chosen)
        cur_domain = doms[k]
        visited_domains.add(cur_domain)
        p = p_new

        # 수렴 단계(탐험 가중치가 충분히 줄어든 뒤)에서 진전이 없는 스텝이 연속되면 중단
        converging = params.lam0 <= 0 or lam <= 0.25 * params.lam0
        stall = stall + 1 if (converging and prog[k] <= 0) else 0
        if stall >= params.patience:
            result.stop_reason = "stalled"
            break
    else:
        result.stop_reason = "max_steps"

    result.final_angle_deg = angle(p, g) * DEG
    result.q_vec, result.g_vec = q, g
    return result


# ---------------------------------------------------------------- 전체 실행
def run_navigation(
    question: str,
    goal: str,
    searcher: Searcher,
    params: NavParams,
    llm: Optional[JSONChat] = None,
    cache: Optional[JsonCache] = None,
    n_pool: int = 50,
    context_chars: int = 1500,
    max_retries: int = 2,
    progress: Optional[Callable[[int, int], None]] = None,
) -> tuple[NavResult, Optional[SieveResult]]:
    """질문 + 목표 조건으로 후보 풀을 만들고(llm이 있으면 2차 채점까지), 항해한다.

    llm=None이면 임베딩만으로 풀을 만들고 sieve 항은 0 (빠른 모드).
    """
    combined = f"{question}\n목표 조건: {goal}"
    space = build_note_space(searcher)
    q, g = searcher.embed_query(question), searcher.embed_query(goal)
    sieve_res: Optional[SieveResult] = None
    if llm is None:
        cands = stage1_candidates(combined, searcher, n_pool, context_chars)
        pool = {c.note_path: 0.0 for c in cands}
    else:
        sieve_res = run_sieve(
            combined, searcher, llm, cache or JsonCache(), n=n_pool,
            context_chars=context_chars, max_retries=max_retries, progress=progress,
        )
        pool = {s.candidate.note_path: (s.composite or 0.0) / 10.0 for s in sieve_res.scored if not s.failed}
    return navigate(q, g, space, pool, params), sieve_res
