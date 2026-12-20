"""단위구면 위의 기하 연산. 항해 알고리즘(5~7단계)의 수학적 기반.

기호:  p = 현재 위치(단위벡터), g = 목표 방향(단위벡터), V = 후보 벡터들(N x D, 각 행 단위벡터)

핵심 아이디어
  접선 방향  t = normalize(g - (g.p) p)   : p에서 g로 가는 대원(geodesic)의 출발 방향
  나침반     cos_i = cos(angle(V_i 의 접선 투영, t))   : 후보 i가 '목표 쪽'을 얼마나 가리키는가
  이동       exp_map(p, t, theta) = p cos(theta) + t sin(theta)

내부 계산은 float64로 한다 (인덱스 벡터는 float32).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

EPS = 1e-9


# ---------------------------------------------------------------- 기본 연산
def normalize(x: np.ndarray, eps: float = EPS) -> np.ndarray:
    """벡터(1차원) 또는 행 단위(2차원) 정규화. 영벡터는 그대로 둔다."""
    x = np.asarray(x, dtype=np.float64)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(n < eps, 1.0, n)


def angle(a: np.ndarray, b: np.ndarray) -> float:
    """두 단위벡터 사이의 각도(라디안, 0~pi)."""
    c = float(np.dot(np.asarray(a, np.float64), np.asarray(b, np.float64)))
    return float(np.arccos(np.clip(c, -1.0, 1.0)))


def project_tangent(V: np.ndarray, p: np.ndarray) -> np.ndarray:
    """p에서의 접평면으로 투영: v - (v.p) p. V는 1차원 또는 2차원."""
    V = np.asarray(V, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    if V.ndim == 1:
        return V - np.dot(V, p) * p
    return V - (V @ p)[:, None] * p[None, :]


def tangent_toward(p: np.ndarray, g: np.ndarray, eps: float = 1e-8) -> Optional[np.ndarray]:
    """p에서 g로 향하는 단위 접선벡터. g가 p와 같거나 정반대라 방향이 정의되지 않으면 None."""
    p = np.asarray(p, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    t = project_tangent(g, p)
    n = np.linalg.norm(t)
    if n < eps:
        return None
    return t / n


def exp_map(p: np.ndarray, t: np.ndarray, theta: float) -> np.ndarray:
    """p에서 단위 접선 t 방향으로 theta(라디안)만큼 대원을 따라 이동한 점."""
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    return normalize(p * np.cos(theta) + t * np.sin(theta))


def slerp(a: np.ndarray, b: np.ndarray, frac: float) -> np.ndarray:
    """구면 선형 보간. frac=0 -> a, frac=1 -> b. 정반대 벡터는 경로가 유일하지 않아 ValueError."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    omega = angle(a, b)
    if omega > np.pi - 1e-6:
        raise ValueError("정반대 벡터 사이의 구면 보간은 정의되지 않습니다.")
    s = np.sin(omega)
    if s < 1e-8:                                   # 거의 같은 점: 선형 보간으로 충분
        return normalize((1.0 - frac) * a + frac * b)
    return normalize((np.sin((1.0 - frac) * omega) * a + np.sin(frac * omega) * b) / s)


# ---------------------------------------------------------------- 나침반
def tangent_cosines(
    V: np.ndarray, p: np.ndarray, t: np.ndarray, min_sin: float = 1e-3
) -> np.ndarray:
    """각 후보 v_i를 p의 접평면에 투영한 방향과 목표 접선 t 사이의 코사인.

    V의 행은 단위벡터여야 한다. t는 p에 직교하는 단위벡터이므로
        (v - (v.p)p) . t = v . t,    |v - (v.p)p| = sqrt(1 - (v.p)^2)
    이라서 N x D 투영 행렬을 만들지 않고 계산할 수 있다.
    p에서 각도 min_sin(라디안) 이내이거나 정반대인 후보는 방향이 정의되지 않아 0으로 둔다.
    """
    V = np.asarray(V, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64)
    num = V @ t
    den = np.sqrt(np.clip(1.0 - (V @ p) ** 2, 0.0, None))
    out = np.zeros(V.shape[0], dtype=np.float64)
    ok = den > min_sin
    out[ok] = num[ok] / den[ok]
    return np.clip(out, -1.0, 1.0)


def navigation_cosines(V: np.ndarray, p: np.ndarray, g: np.ndarray) -> np.ndarray:
    """위치 p에서 목표 g로 가려 할 때 후보들의 나침반 값. p와 g가 같거나 정반대면 전부 0."""
    t = tangent_toward(p, g)
    if t is None:
        return np.zeros(np.asarray(V).shape[0], dtype=np.float64)
    return tangent_cosines(V, p, t)


def angle_gain(p_old: np.ndarray, p_new: np.ndarray, g: np.ndarray) -> float:
    """이동 전후 목표까지 각도의 감소량(라디안). 양수 = 목표에 가까워짐. 8단계 '기여도' 계산용."""
    return angle(p_old, g) - angle(p_new, g)


# ---------------------------------------------------------------- centering
def center_vectors(
    V: np.ndarray, mean: Optional[np.ndarray] = None, dtype=np.float32
) -> np.ndarray:
    """공통 평균 성분을 빼고 다시 정규화. 임베딩이 좁은 원뿔에 몰려 있을 때 각도 구분력을 높인다."""
    V64 = np.asarray(V, dtype=np.float64)
    mu = V64.mean(axis=0) if mean is None else np.asarray(mean, dtype=np.float64)
    return normalize(V64 - mu).astype(dtype)


# ---------------------------------------------------------------- 진단: 각도 분포 / hubness
def _masked_sim_chunks(V: np.ndarray, groups: np.ndarray, chunk: int = 1024):
    """(시작 행, 유사도 블록) 생성. 같은 그룹(= 같은 노트, 자기 자신 포함)은 -inf로 가린다."""
    n = V.shape[0]
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        S = V[s:e] @ V.T
        S[groups[s:e, None] == groups[None, :]] = -np.inf
        yield s, S


def pair_cosine_stats(
    V: np.ndarray, groups: np.ndarray, n_pairs: int = 20000, seed: int = 0
) -> dict:
    """서로 다른 그룹(노트)에서 무작위로 뽑은 쌍의 코사인 통계."""
    V = np.asarray(V, dtype=np.float64)
    n = V.shape[0]
    rng = np.random.default_rng(seed)
    i, j = rng.integers(0, n, n_pairs), rng.integers(0, n, n_pairs)
    ok = groups[i] != groups[j]
    if not ok.any():
        return {"mean": float("nan"), "std": float("nan"), "mean_angle_deg": float("nan")}
    cos = np.einsum("ij,ij->i", V[i[ok]], V[j[ok]])
    return {
        "mean": float(cos.mean()),
        "std": float(cos.std()),
        "mean_angle_deg": float(np.degrees(np.arccos(np.clip(cos, -1, 1))).mean()),
    }


def nearest_neighbor_cosine(V: np.ndarray, groups: np.ndarray) -> float:
    """각 청크에서 '다른 노트' 중 가장 가까운 청크와의 코사인 평균."""
    V = np.asarray(V, dtype=np.float64)
    best = []
    for _, S in _masked_sim_chunks(V, groups):
        m = S.max(axis=1)
        best.extend(m[np.isfinite(m)])
    return float(np.mean(best)) if best else float("nan")


def k_occurrence(V: np.ndarray, groups: np.ndarray, k: int = 10) -> np.ndarray:
    """각 청크가 '다른 노트 청크들의 k-최근접 이웃 목록'에 몇 번 등장하는지."""
    V = np.asarray(V, dtype=np.float64)
    n = V.shape[0]
    counts = np.zeros(n, dtype=np.int64)
    kk = min(k, n - 1)
    if kk < 1:
        return counts
    for _, S in _masked_sim_chunks(V, groups):
        idx = np.argpartition(-S, kk - 1, axis=1)[:, :kk]
        vals = np.take_along_axis(S, idx, axis=1)
        np.add.at(counts, idx[np.isfinite(vals)], 1)
    return counts


def skewness(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    s = x.std()
    return 0.0 if s == 0 else float(((x - x.mean()) ** 3).mean() / s**3)


def hubness_report(V: np.ndarray, groups: np.ndarray, k: int = 10) -> dict:
    """skew가 클수록 일부 청크가 '허브'로 모든 질문에 끌려온다. anti_hub_frac은 한 번도 이웃이 못 된 청크 비율."""
    counts = k_occurrence(V, groups, k)
    return {
        "skew": skewness(counts),
        "max_k_occurrence": int(counts.max()) if counts.size else 0,
        "anti_hub_frac": float((counts == 0).mean()) if counts.size else 0.0,
    }
