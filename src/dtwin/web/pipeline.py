"""재작성 5/5: 웹 화면용 파이프라인 — 키워드 연상 탐색(walk) + 문장 생성/정렬(compose)을 JSON으로 돌려준다.

walk/compose/keywords 모듈은 호출 시점에 가져온다(`_deps`). 취소는 threading.Event로 전달한다.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional
from urllib.parse import quote

from pydantic import BaseModel, field_validator

ProgressFn = Callable[[str, int, int], None]      # (단계 설명, 완료, 전체)

_MAX_KEYWORDS = 5
_MAX_KEYWORD_LEN = 40


# ---------------------------------------------------------------- 요청
def _clean_keywords(v: Any, label: str) -> list[str]:
    if isinstance(v, str):
        items = [v]
    elif isinstance(v, (list, tuple)):
        items = list(v)
    else:
        raise ValueError(f"{label}는 목록이어야 합니다.")
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        s = str(item).strip()
        if not s:
            continue
        if len(s) > _MAX_KEYWORD_LEN:
            raise ValueError(f"{label}는 각각 {_MAX_KEYWORD_LEN}자 이내여야 합니다.")
        key = s.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    if not 1 <= len(out) <= _MAX_KEYWORDS:
        raise ValueError(f"{label}는 1~{_MAX_KEYWORDS}개여야 합니다.")
    return out


class RunRequest(BaseModel):
    input_keywords: list[str]
    output_keywords: list[str]
    n0: int = 2
    r: int = 3
    depth: int = 4
    use_judge: bool = True

    @field_validator("input_keywords", mode="before")
    @classmethod
    def _input_keywords(cls, v):
        return _clean_keywords(v, "입력 키워드")

    @field_validator("output_keywords", mode="before")
    @classmethod
    def _output_keywords(cls, v):
        return _clean_keywords(v, "아웃풋 키워드")

    @field_validator("n0")
    @classmethod
    def _n0(cls, v):
        if not 1 <= v <= 4:
            raise ValueError("시작 노트 수(n0)는 1~4 사이여야 합니다.")
        return v

    @field_validator("r")
    @classmethod
    def _r(cls, v):
        if not 2 <= v <= 4:
            raise ValueError("분기 수(r)는 2~4 사이여야 합니다.")
        return v

    @field_validator("depth")
    @classmethod
    def _depth(cls, v):
        if not 2 <= v <= 5:
            raise ValueError("깊이(depth)는 2~5 사이여야 합니다.")
        return v


@dataclass
class PipelineOutput:
    result: dict
    raw: dict                       # 리포트 저장용 원본 객체들 (직렬화하지 않음)


# ---------------------------------------------------------------- 예상치
def estimate(req: RunRequest, cfg: Any) -> dict:
    """예상 최종 문장 수와 대략 소요 시간(초)을 계산한다. walk_max_leaves 초과 여부도 함께 돌려준다."""
    n_leaves = req.n0 * (req.r ** req.depth)
    max_leaves = getattr(cfg, "walk_max_leaves", 300)
    llm_calls = 1
    nodes = req.n0
    for _ in range(req.depth):
        llm_calls += nodes * req.r
        nodes *= req.r
    llm_calls += n_leaves                 # 문장 생성
    llm_calls += max(1, n_leaves // req.r) # 정렬(대략)
    seconds_per_call = 8.0 if req.use_judge else 0.5
    return {
        "n_leaves": n_leaves,
        "max_leaves": max_leaves,
        "exceeds_limit": n_leaves > max_leaves,
        "estimated_llm_calls": llm_calls,
        "estimated_seconds": round(llm_calls * seconds_per_call),
    }


# ---------------------------------------------------------------- 의존 모듈 (지연 import)
def _deps() -> SimpleNamespace:
    from .. import compose, report, walk
    from ..cache import JsonCache
    from ..keywords import KeywordStore
    from ..llm import OllamaChat

    return SimpleNamespace(
        run_walk=walk.run_walk,
        WalkParams=walk.WalkParams,
        WalkCancelled=walk.WalkCancelled,
        compose_all=compose.compose_all,
        ComposeCancelled=compose.ComposeCancelled,
        render_report=report.render_report,
        save_report=report.save_report,
        ReportParams=report.ReportParams,
        KeywordStore=KeywordStore,
        OllamaChat=OllamaChat,
        JsonCache=JsonCache,
    )


# ---------------------------------------------------------------- 보조 함수
def obsidian_uri(vault_name: str, note_path: str) -> str:
    """obsidian://open?vault=...&file=... (한글·공백·슬래시 인코딩, .md 제거)."""
    file = note_path[:-3] if note_path.lower().endswith(".md") else note_path
    return f"obsidian://open?vault={quote(vault_name, safe='')}&file={quote(file, safe='')}"


def _f(x, default: Optional[float] = None) -> Optional[float]:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------- 직렬화
def _serialize_nodes(walk_result: Any, vault_name: str) -> list[dict]:
    out = []
    for nid, node in walk_result.nodes.items():
        out.append({
            "id": nid, "parent_id": node.parent_id, "level": node.level, "title": node.title,
            "note_path": node.note_path, "domain": node.domain, "bridge_term": node.bridge_term,
            "bridge_text": node.bridge_text, "judge_score": _f(node.judge_score),
            "embed_score": _f(node.embed_score), "judge_failed": bool(node.judge_failed),
            "obsidian_uri": obsidian_uri(vault_name, node.note_path),
        })
    return out


def _group_path_of(composed: Any, leaf_id: int) -> list:
    """정렬 그룹 트리에서 이 leaf가 속한 위치의 인덱스 경로(얕은 요약, UI의 그룹 경계 표시용)."""
    def walk_group(group, trail):
        for idx, item in enumerate(group.items):
            new_trail = trail + [idx]
            if hasattr(item, "items"):
                r = walk_group(item, new_trail)
                if r is not None:
                    return r
            elif item == leaf_id:
                return new_trail
        return None

    return walk_group(composed.order, []) or []


def serialize_pipeline_result(
    *, input_keywords: list[str], output_keywords: list[str], walk_params: Any,
    walk_result: Any, composed: Any, vault_name: str, elapsed: float,
) -> dict:
    nodes = _serialize_nodes(walk_result, vault_name)

    sentences = []
    for rank, leaf_id in enumerate(composed.ordered_leaf_ids, 1):
        leaf = composed.leaves[leaf_id]
        path = [
            {
                "title": n.title, "note_path": n.note_path,
                "obsidian_uri": obsidian_uri(vault_name, n.note_path),
            }
            for n in leaf.path
        ]
        bridges = [{"term": b.term, "text": "", "status": b.status} for b in leaf.bridges]
        sentences.append({
            "rank": rank, "text": leaf.sentence.text, "leaf_id": leaf_id, "path": path,
            "bridges": bridges,
            "labels": {
                "weak_bridges": leaf.weak_bridges, "reflect": leaf.reflect,
                "fallback": bool(leaf.sentence.fallback),
            },
            "group_path": _group_path_of(composed, leaf_id),
        })

    weights_by_round = [list(w) for w in walk_result.weights_by_round]
    return {
        "input_keywords": input_keywords, "output_keywords": output_keywords,
        "params": {
            "n0": walk_params.n0, "r": walk_params.r, "depth": walk_params.depth,
            "judge_weight": walk_params.judge_weight,
        },
        "weights_by_round": weights_by_round,
        "nodes": nodes,
        "sentences": sentences,
        "groups": None,            # 평탄화된 sentences의 group_path로 UI에서 그룹 경계를 재구성
        "stats": {
            "leaves": len(walk_result.leaves),
            "llm_calls": walk_result.stats.llm_calls + composed.stats.llm_calls,
            "cache_hits": walk_result.stats.cache_hits + composed.stats.cache_hits,
            "fallbacks": walk_result.stats.fallbacks + composed.stats.fallbacks,
            "elapsed_sec": round(elapsed, 1),
        },
        "warnings": list(walk_result.warnings),
    }


# ---------------------------------------------------------------- 실행
def run_pipeline(
    req: RunRequest, cfg: Any, searcher: Any,
    progress: Optional[ProgressFn] = None, cancel: Optional[Any] = None,
) -> PipelineOutput:
    d = _deps()
    t0 = time.time()
    emit = progress or (lambda stage, done=0, total=0: None)

    walk_params = d.WalkParams.from_config(cfg, n0=req.n0, r=req.r, depth=req.depth)
    llm = d.OllamaChat(
        cfg.ollama_host, cfg.llm_model, temperature=cfg.sieve_temperature,
        num_ctx=cfg.llm_num_ctx, timeout=cfg.llm_timeout, seed=cfg.sieve_seed,
    )
    judge_llm = llm if req.use_judge else None

    emit("키워드 추출 중", 0, 0)
    kw_cache = d.JsonCache(cfg.cache_dir / "keywords_cache.jsonl")
    keyword_store = d.KeywordStore(
        llm, kw_cache, context_chars=cfg.keywords_context_chars, min_n=cfg.keywords_min,
        max_n=cfg.keywords_max, max_links=cfg.keywords_max_links,
    )

    from ..vault import load_vault
    notes = load_vault(cfg).notes
    notes_by_path = {n.path: n for n in notes}

    walk_cache = d.JsonCache(cfg.cache_dir / "walk_cache.jsonl")
    walk_result = d.run_walk(
        req.input_keywords, req.output_keywords, searcher, keyword_store, notes_by_path,
        judge_llm, walk_cache, walk_params, max_retries=cfg.sieve_retries,
        progress=lambda stage, done, total: emit(f"탐색 {stage}", done, total), cancel=cancel,
    )

    emit("문장 생성 중", 0, len(walk_result.leaves))
    sent_cache = d.JsonCache(cfg.cache_dir / "compose_cache.jsonl")
    order_cache = d.JsonCache(cfg.cache_dir / "order_cache.jsonl")
    composed = d.compose_all(
        walk_result, searcher, notes_by_path, judge_llm, sent_cache, order_cache,
        req.input_keywords, req.output_keywords, max_chars=cfg.compose_sentence_max_chars,
        bridge_min_cos=cfg.compose_bridge_min_cos, max_retries=cfg.sieve_retries,
        order_retries=cfg.compose_order_retries, workers=cfg.compose_workers,
        progress=lambda stage, done, total: emit(
            "문장 생성" if stage == "compose" else "정렬", done, total,
        ),
        cancel=cancel,
    )

    result = serialize_pipeline_result(
        input_keywords=req.input_keywords, output_keywords=req.output_keywords,
        walk_params=walk_params, walk_result=walk_result, composed=composed,
        vault_name=Path(cfg.vault_path).name, elapsed=time.time() - t0,
    )
    raw = {
        "input_keywords": req.input_keywords, "output_keywords": req.output_keywords,
        "walk_params": walk_params, "walk_result": walk_result, "composed": composed,
    }
    return PipelineOutput(result=result, raw=raw)


def save_job_report(raw: dict, cfg: Any) -> str:
    d = _deps()
    params = d.ReportParams(raw["input_keywords"], raw["output_keywords"], raw["walk_params"])
    text = d.render_report(params, raw["walk_result"], raw["composed"])
    return str(d.save_report(text, raw["input_keywords"], cfg.report_dir))


