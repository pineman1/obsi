"""재작성 3/5: 키워드 연상 분기 탐색 (walk).

입력 키워드에서 출발해, 매 라운드 노트의 키워드를 "다리" 삼아 r개씩 가지를 쳐서
깊이 n까지 확장하는 분기 트리를 만든다. 초반은 입력 키워드 중심, 후반은 아웃풋 키워드
중심으로 가중치가 선형 보간되어 바뀐다 (담금질/Simulated Annealing과 같은 감각).
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .cache import JsonCache, make_key
from .geometry import normalize
from .jsonutil import JSONChat, chat_json
from .keywords import Keyword, KeywordStore
from .models import Note
from .search import NoteHit, Searcher

WALK_VERSION = 1


class WalkCancelled(Exception):
    """진행 중 취소 플래그가 설정되어 중단되었음을 알린다."""


# ---------------------------------------------------------------- 파라미터
@dataclass
class WalkParams:
    n0: int = 2
    r: int = 3
    depth: int = 4
    start_pool: int = 10
    candidates: int = 5
    judge_weight: float = 0.6
    link_bonus: float = 0.15
    weights_early: tuple[float, float, float] = (0.7, 0.3, 0.0)
    weights_mid: tuple[float, float, float] = (0.45, 0.45, 0.10)
    weights_late: tuple[float, float, float] = (0.10, 0.30, 0.60)
    merge_duplicate_leaves: bool = False
    max_leaves: int = 300
    seed: int = 0

    def __post_init__(self) -> None:
        if self.n0 <= 0 or self.r <= 0 or self.depth <= 0:
            raise ValueError("walk_n0/walk_r/walk_depth는 1 이상이어야 합니다.")
        if self.n0 * (self.r ** self.depth) > self.max_leaves:
            raise ValueError(
                f"예상 잎 개수(n0={self.n0} * r={self.r}^depth={self.depth} "
                f"= {self.n0 * (self.r ** self.depth)})가 walk_max_leaves({self.max_leaves})를 넘습니다."
            )

    @classmethod
    def from_config(cls, cfg, **overrides) -> "WalkParams":
        base = dict(
            n0=cfg.walk_n0, r=cfg.walk_r, depth=cfg.walk_depth, start_pool=cfg.walk_start_pool,
            candidates=cfg.walk_candidates, judge_weight=cfg.walk_judge_weight,
            link_bonus=cfg.walk_link_bonus, weights_early=tuple(cfg.walk_weights_early),
            weights_mid=tuple(cfg.walk_weights_mid), weights_late=tuple(cfg.walk_weights_late),
            merge_duplicate_leaves=cfg.walk_merge_duplicate_leaves, max_leaves=cfg.walk_max_leaves,
            seed=cfg.walk_seed,
        )
        base.update(overrides)
        return cls(**base)


# ---------------------------------------------------------------- 가중치 보간
def round_weights(t: int, n: int, p: WalkParams) -> tuple[float, float, float]:
    """라운드 t(1..n)의 [입력, 노트키워드, 아웃풋] 가중치. u=(t-1)/(n-1) (n=1이면 u=1)을 구간별 선형 보간."""
    u = 1.0 if n <= 1 else (t - 1) / (n - 1)
    early, mid, late = np.array(p.weights_early), np.array(p.weights_mid), np.array(p.weights_late)
    if u <= 0.5:
        frac = u / 0.5
        w = early + (mid - early) * frac
    else:
        frac = (u - 0.5) / 0.5
        w = mid + (late - mid) * frac
    s = w.sum()
    w = w / s if s > 0 else np.array([1.0, 0.0, 0.0])
    return float(w[0]), float(w[1]), float(w[2])


LEVEL0_WEIGHTS = (1.0, 0.0, 0.0)


# ---------------------------------------------------------------- 결과 구조
@dataclass
class Node:
    id: int
    parent_id: Optional[int]
    level: int
    note_path: str
    title: str
    domain: str
    bridge_term: Optional[str] = None       # 부모 -> 이 노드로 이어지는 분기 키워드 (레벨 0은 None)
    bridge_text: Optional[str] = None       # LLM이 설명한 "왜 이어지는가" 한 줄
    judge_score: Optional[float] = None     # 0~10 (레벨 0도 LLM 판단 점수)
    embed_score: float = 0.0                # min-max 정규화된 임베딩 점수
    judge_failed: bool = False
    children_ids: list[int] = field(default_factory=list)


@dataclass
class DeadEnd:
    """후보가 하나도 없어 더 확장할 수 없는 가지."""
    parent_id: int
    level: int
    reason: str = "no_candidates"


@dataclass
class WalkStats:
    llm_calls: int = 0
    cache_hits: int = 0
    fallbacks: int = 0                      # judge_failed 횟수


@dataclass
class WalkResult:
    params: WalkParams
    weights_by_round: list[tuple[float, float, float]]
    roots: list[int]
    nodes: dict[int, Node] = field(default_factory=dict)
    leaves: list[int] = field(default_factory=list)
    dead_ends: list[DeadEnd] = field(default_factory=list)
    stats: WalkStats = field(default_factory=WalkStats)
    warnings: list[str] = field(default_factory=list)
    merged_leaves: dict[int, list[int]] = field(default_factory=dict)   # merge_duplicate_leaves=True일 때: 대표 leaf id -> 합쳐진 leaf id들

    def path_to(self, node_id: int) -> list[Node]:
        """루트부터 이 노드까지의 경로."""
        chain: list[Node] = []
        cur: Optional[int] = node_id
        while cur is not None:
            node = self.nodes[cur]
            chain.append(node)
            cur = node.parent_id
        return list(reversed(chain))


def _domain_of(top: Optional[str], slot: Optional[str]) -> str:
    top = top or "?"
    return top if not slot else f"{top}/{slot}"


def _min_max_norm(scores: list[float]) -> list[float]:
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [1.0 for _ in scores]
    return [(s - lo) / (hi - lo) for s in scores]


def _combine(judge: Optional[float], embed_norm: float, weight: float) -> float:
    if judge is None:
        return embed_norm
    return weight * (judge / 10.0) + (1 - weight) * embed_norm


# ---------------------------------------------------------------- LLM 판단: 레벨 0
START_SYSTEM = """당신은 개인 노트를 평가하는 도우미입니다.
아래 입력 키워드에 가장 부합하는 노트를 찾고 있습니다. 각 후보 노트 발췌를 읽고,
"입력 키워드에 가장 부합하는 정도"를 0~10 정수로 채점하세요.
JSON 객체 하나만 출력하세요: {"scores": {"1": 0~10, "2": 0~10, ...}}"""

START_RETRY = "JSON 형식이 올바르지 않습니다. 모든 후보 번호에 대해 점수를 담은 JSON 객체 하나만 다시 출력하세요."


def _parse_scores_by_index(obj: Optional[dict], n: int) -> Optional[dict[int, float]]:
    if not obj or not isinstance(obj.get("scores"), dict):
        return None
    out: dict[int, float] = {}
    for k, v in obj["scores"].items():
        try:
            idx = int(str(k).strip())
        except ValueError:
            continue
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        out[idx] = min(10.0, max(0.0, float(v)))
    if not all((i + 1) in out for i in range(n)):
        return None
    return out


def _judge_candidates_llm(
    llm: Optional[JSONChat], system: str, user: str, n: int, retry_message: str, max_retries: int,
) -> tuple[Optional[dict[int, float]], int]:
    """공용: 후보 n개를 한 번의 호출로 0~10 채점한다. (점수맵 또는 None, 호출 횟수)."""
    if llm is None:
        return None, 0
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    parsed, _raw, n_calls = chat_json(
        llm, messages, lambda obj: _parse_scores_by_index(obj, n), retry_message, max_retries=max_retries,
    )
    return parsed, n_calls


def select_start_notes(
    input_vec: np.ndarray,
    searcher: Searcher,
    llm: Optional[JSONChat],
    params: WalkParams,
    input_keyword_text: str,
    max_retries: int = 2,
    stats: Optional[WalkStats] = None,
) -> list[NoteHit]:
    """레벨 0: q0=input_vec으로 rank_notes 상위 start_pool개를 뽑고 LLM+임베딩으로 N0개를 고른다."""
    pool = searcher.rank_notes(input_vec, params.start_pool)
    if not pool:
        return []
    user = f"[입력 키워드]\n{input_keyword_text}\n\n[후보]\n" + "\n\n".join(
        f"{i+1}. 제목: {c.title}\n{c.excerpt}" for i, c in enumerate(pool)
    )
    judge, n_calls = _judge_candidates_llm(llm, START_SYSTEM, user, len(pool), START_RETRY, max_retries)
    if stats:
        stats.llm_calls += n_calls
        if llm is not None and judge is None:
            stats.fallbacks += 1
    embed_norm = _min_max_norm([c.score for c in pool])
    scored = [
        (_combine(judge.get(i + 1) if judge else None, embed_norm[i], params.judge_weight), i)
        for i in range(len(pool))
    ]
    scored.sort(key=lambda x: (-x[0], pool[x[1]].note_path))

    chosen: list[NoteHit] = []
    chosen_domains: set[str] = set()
    # 1차: 서로 다른 도메인끼리 우선 선택
    for _, i in scored:
        if len(chosen) >= params.n0:
            break
        c = pool[i]
        dom = _domain_of(c.top_folder, c.slot_folder)
        if dom in chosen_domains:
            continue
        chosen.append(c)
        chosen_domains.add(dom)
    # 2차: 부족하면 도메인 겹침 허용
    if len(chosen) < params.n0:
        chosen_paths = {c.note_path for c in chosen}
        for _, i in scored:
            if len(chosen) >= params.n0:
                break
            c = pool[i]
            if c.note_path in chosen_paths:
                continue
            chosen.append(c)
            chosen_paths.add(c.note_path)
    return chosen


# ---------------------------------------------------------------- 분기 키워드 선택
def _kw_vec(searcher: Searcher, kw: Keyword) -> np.ndarray:
    return searcher.embed_text(f"{kw.term}: {kw.gloss}" if kw.gloss else kw.term)


def select_branch_keywords(
    note: Note,
    keyword_store: KeywordStore,
    searcher: Searcher,
    r: int,
    e_in: Optional[np.ndarray],
    e_out: Optional[np.ndarray],
    w_in: float,
    w_out: float,
    link_bonus: float,
    diversity_max_cos: float = 0.85,
) -> list[Keyword]:
    """점수 = idf + 0.5*cos(e_kw, g_t) + (링크면 link_bonus). 탐욕적으로 r개를 고르되 서로 cos>0.85면 건너뜀."""
    kws = keyword_store.get_or_extract(note)
    if not kws:
        return []
    g_parts = []
    if w_in > 0 and e_in is not None:
        g_parts.append(w_in * e_in)
    if w_out > 0 and e_out is not None:
        g_parts.append(w_out * e_out)
    g = normalize(np.sum(g_parts, axis=0)) if g_parts else None

    scored = []
    for kw in kws:
        score = kw.idf
        if g is not None:
            score += 0.5 * float(_kw_vec(searcher, kw) @ g)
        if kw.kind == "링크":
            score += link_bonus
        scored.append((score, kw))
    scored.sort(key=lambda x: (-x[0], x[1].term))

    chosen: list[Keyword] = []
    chosen_vecs: list[np.ndarray] = []
    for _, kw in scored:
        if len(chosen) >= r:
            break
        v = _kw_vec(searcher, kw)
        if any(float(v @ cv) > diversity_max_cos for cv in chosen_vecs):
            continue
        chosen.append(kw)
        chosen_vecs.append(v)
    return chosen


# ---------------------------------------------------------------- LLM 판단: 라운드(분기)
ROUND_SYSTEM = """당신은 개인 노트 사이의 연상 다리를 평가하는 도우미입니다.
현재 노트에서 분기 키워드를 통해 다음 노트로 이어지려 합니다. 각 후보 노트에 대해
(1) 분기 키워드로 실제로 이어지는가, (2) 이번 라운드의 초점에 부합하는가를 함께 보고 0~10 정수로 채점하세요.
JSON 객체 하나만 출력하세요: {"scores": {"1": 0~10, ...}, "bridge": "현재 노트에서 선택된 노트로 키워드를 통해 이어지는 이유 한 줄"}"""

ROUND_RETRY = "JSON 형식이 올바르지 않습니다. 모든 후보 번호의 점수와 bridge 문장을 담은 JSON 객체 하나만 다시 출력하세요."


def _focus_text(w_in: float, w_note: float, w_out: float, input_text: str, output_text: str) -> str:
    return (
        f"입력 키워드 '{input_text}'를 {w_in*100:.0f}%, 노트 키워드를 {w_note*100:.0f}%, "
        f"아웃풋 키워드 '{output_text}'를 {w_out*100:.0f}% 비중으로 본다."
    )


def _parse_round_judge(obj: Optional[dict], n: int) -> Optional[dict]:
    scores = _parse_scores_by_index(obj, n) if obj else None
    if scores is None:
        return None
    bridge = str((obj or {}).get("bridge", "")).strip()
    return {"scores": scores, "bridge": bridge}


def _round_cache_key(
    model_name: str, note: Note, bridge_kw: Keyword, candidates: list[NoteHit],
    note_hashes: dict[str, str], w_in: float, w_note: float, w_out: float,
    input_text: str, output_text: str,
) -> str:
    cand_sig = [(c.note_path, note_hashes.get(c.note_path, "")) for c in candidates]
    return make_key(
        "walk_round", WALK_VERSION, model_name, note.content_hash, bridge_kw.term,
        cand_sig, round(w_in, 2), round(w_note, 2), round(w_out, 2), input_text, output_text,
    )


def judge_round(
    note: Note,
    note_excerpt: str,
    bridge_kw: Keyword,
    candidates: list[NoteHit],
    llm: Optional[JSONChat],
    cache: JsonCache,
    note_hashes: dict[str, str],
    w_in: float,
    w_note: float,
    w_out: float,
    input_text: str,
    output_text: str,
    max_retries: int = 2,
    stats: Optional[WalkStats] = None,
) -> tuple[Optional[dict[int, float]], str, bool]:
    """후보들을 한 번의 호출로 판단. (점수맵 또는 None, bridge 문장, judge_failed)."""
    if not candidates:
        return None, "", False
    key = _round_cache_key(
        llm.model_name if llm else "none", note, bridge_kw, candidates, note_hashes, w_in, w_note, w_out,
        input_text, output_text,
    )
    hit = cache.get(key)
    if isinstance(hit, dict) and isinstance(hit.get("scores"), dict):
        if stats:
            stats.cache_hits += 1
        return {int(k): float(v) for k, v in hit["scores"].items()}, hit.get("bridge", ""), False

    if llm is None:
        return None, "", True

    focus = _focus_text(w_in, w_note, w_out, input_text, output_text)
    user = (
        f"[현재 노트]\n제목: {note.title}\n{note_excerpt}\n\n"
        f"[분기 키워드]\n{bridge_kw.term}: {bridge_kw.gloss}\n\n"
        f"[이번 라운드 초점]\n{focus}\n\n"
        f"[후보]\n" + "\n\n".join(f"{i+1}. 제목: {c.title}\n{c.excerpt}" for i, c in enumerate(candidates))
    )
    messages = [{"role": "system", "content": ROUND_SYSTEM}, {"role": "user", "content": user}]
    parsed, _raw, n_calls = chat_json(
        llm, messages, lambda obj: _parse_round_judge(obj, len(candidates)), ROUND_RETRY, max_retries=max_retries,
    )
    if stats:
        stats.llm_calls += n_calls
    if parsed is None:
        if stats:
            stats.fallbacks += 1
        return None, "", True
    cache.set(key, {"scores": {str(k): v for k, v in parsed["scores"].items()}, "bridge": parsed["bridge"]})
    return parsed["scores"], parsed["bridge"], False


# ---------------------------------------------------------------- 메인 실행
def run_walk(
    input_keywords: list[str],
    output_keywords: list[str],
    searcher: Searcher,
    keyword_store: KeywordStore,
    notes_by_path: dict[str, Note],
    llm: Optional[JSONChat],
    cache: JsonCache,
    params: WalkParams,
    max_retries: int = 2,
    progress: Optional[Callable[[str, int, int], None]] = None,
    cancel: Optional[threading.Event] = None,
) -> WalkResult:
    """전체 트리(레벨 0..depth)를 만든다. progress(stage, done, total), cancel이 set되면 WalkCancelled."""
    n = params.depth
    weights = [round_weights(t, n, params) for t in range(1, n + 1)]
    result = WalkResult(params=params, weights_by_round=weights, roots=[])

    note_hashes = {p: nt.content_hash for p, nt in notes_by_path.items()}
    input_text = ", ".join(input_keywords)
    output_text = ", ".join(output_keywords)
    e_in = normalize(np.mean([searcher.embed_text(k) for k in input_keywords], axis=0))
    e_out = normalize(np.mean([searcher.embed_text(k) for k in output_keywords], axis=0))

    def _check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise WalkCancelled()

    next_id = 0

    def new_node(parent_id, level, hit: NoteHit, bridge_term, bridge_text, judge_score, embed_score, judge_failed) -> Node:
        nonlocal next_id
        node = Node(
            id=next_id, parent_id=parent_id, level=level, note_path=hit.note_path, title=hit.title,
            domain=_domain_of(hit.top_folder, hit.slot_folder), bridge_term=bridge_term, bridge_text=bridge_text,
            judge_score=judge_score, embed_score=embed_score, judge_failed=judge_failed,
        )
        result.nodes[next_id] = node
        next_id += 1
        return node

    # ---------- 레벨 0 ----------
    _check_cancel()
    start_hits = select_start_notes(e_in, searcher, llm, params, input_text, max_retries, result.stats)
    for hit in start_hits:
        node = new_node(None, 0, hit, None, None, None, hit.score, False)
        result.roots.append(node.id)
    if progress:
        progress("start", len(result.roots), params.n0)
    if len(result.roots) < params.n0:
        result.warnings.append(
            f"레벨 0 후보가 부족해 시작 노트 {len(result.roots)}/{params.n0}개만 선택되었습니다."
        )

    frontier = list(result.roots)       # 이번 라운드에서 확장할 노드 id들
    for t in range(1, n + 1):
        _check_cancel()
        w_in, w_note, w_out = weights[t - 1]
        new_frontier: list[int] = []
        done = 0
        for parent_id in frontier:
            _check_cancel()
            parent = result.nodes[parent_id]
            note = notes_by_path.get(parent.note_path)
            if note is None:
                result.dead_ends.append(DeadEnd(parent_id, t, "note_missing"))
                done += 1
                continue

            branch_kws = select_branch_keywords(
                note, keyword_store, searcher, params.r, e_in, e_out, w_in, w_out, params.link_bonus,
            )
            if len(branch_kws) < params.r:
                result.warnings.append(
                    f"'{note.title}'(라운드 {t})는 분기 키워드가 {len(branch_kws)}/{params.r}개만 있어 "
                    "가지 수를 줄였습니다."
                )

            path_notes = {nd.note_path for nd in result.path_to(parent_id)}
            sibling_chosen: set[str] = set()
            excerpt = _current_note_excerpt(searcher, note)
            for kw in branch_kws:
                _check_cancel()
                q = normalize(w_in * e_in + w_note * _kw_vec(searcher, kw) + w_out * e_out)
                exclude = path_notes | sibling_chosen
                cands = searcher.rank_notes(q, params.candidates, exclude=exclude)
                if not cands:
                    result.dead_ends.append(DeadEnd(parent_id, t, "no_candidates"))
                    continue

                scores, bridge, failed = judge_round(
                    note, excerpt, kw, cands, llm, cache, note_hashes, w_in, w_note, w_out,
                    input_text, output_text, max_retries, result.stats,
                )
                embed_norm = _min_max_norm([c.score for c in cands])
                combined = [
                    _combine(scores.get(i + 1) if scores else None, embed_norm[i], params.judge_weight)
                    for i in range(len(cands))
                ]
                order = sorted(range(len(cands)), key=lambda i: (-combined[i], cands[i].note_path))
                best_i = order[0]
                best = cands[best_i]
                judge_score = scores.get(best_i + 1) if scores else None
                child = new_node(
                    parent_id, t, best, kw.term, bridge or None, judge_score, embed_norm[best_i], failed,
                )
                parent.children_ids.append(child.id)
                sibling_chosen.add(best.note_path)
                new_frontier.append(child.id)
            done += 1
            if progress:
                progress(f"round_{t}", done, len(frontier))
        frontier = new_frontier

    result.leaves = list(frontier) if n >= 1 else list(result.roots)
    if params.merge_duplicate_leaves:
        _merge_duplicate_leaves(result)
    return result


def _current_note_excerpt(searcher: Searcher, note: Note, chars: int = 400) -> str:
    """현재 노트의 짧은 발췌: 인덱스에 있는 그 노트의 첫 청크들을 chars까지 이어붙인다."""
    parts: list[str] = []
    total = 0
    for c in searcher.chunks:
        if c["note_path"] != note.path:
            continue
        piece = c["text"]
        if parts and total + len(piece) > chars:
            break
        parts.append(piece[:chars])
        total += min(len(piece), chars)
    return "\n\n".join(parts) if parts else note.body[:chars]


def _merge_duplicate_leaves(result: "WalkResult") -> None:
    """같은 마지막 노트를 가진 잎을 대표 하나로 합치고 경로를 기록한다."""
    by_note: dict[str, list[int]] = {}
    for leaf_id in result.leaves:
        by_note.setdefault(result.nodes[leaf_id].note_path, []).append(leaf_id)
    merged: dict[int, list[int]] = {}
    new_leaves: list[int] = []
    for note_path, ids in by_note.items():
        ids_sorted = sorted(ids)
        rep = ids_sorted[0]
        new_leaves.append(rep)
        if len(ids_sorted) > 1:
            merged[rep] = ids_sorted[1:]
    result.leaves = sorted(new_leaves)
    result.merged_leaves = merged
