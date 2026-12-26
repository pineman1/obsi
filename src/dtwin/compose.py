"""재작성 4/5: 잎마다 문장 생성, 다리 확인, 계층 정렬.

탐색(walk)이 끝난 각 잎(경로: 노트0 -키워드1→ 노트1 -키워드2→ ... 노트n)마다 창의적인 문장 하나를
만들고, 전체 문장을 트리 구조를 따라 "말이 되는 순서"로 정렬한다. 사실 검증이 아니라 연상의 질을
보는 것이므로 문장을 버리지 않는다(라벨만 붙인다).
"""
from __future__ import annotations

import re
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .cache import JsonCache, make_key
from .geometry import normalize
from .jsonutil import JSONChat, chat_json
from .models import Note
from .search import Searcher
from .walk import Node, WalkResult

COMPOSE_VERSION = 1
ORDER_VERSION = 1


# ---------------------------------------------------------------- 문장 생성
SENTENCE_SYSTEM = """당신은 개인 노트를 엮어 창의적인 문장을 만드는 도우미입니다.
아래 경로(노트와 그 사이를 잇는 키워드 다리)를 보고, 아웃풋 키워드를 향한 아이디어·관찰·제안을
한국어 1~2문장(최대 {max_chars}자)으로 쓰세요.
규칙:
1. 경로의 노트 내용과 다리(키워드)를 실제로 활용하세요.
2. 노트에 없는 사실을 단정하지 말고, "~하면 어떨까", "~처럼 ~할 수 있다" 같은 제안·비유는 허용됩니다.
3. 노트 이름을 괄호로 나열하지 마세요.
4. JSON 객체 하나만 출력하세요: {{"sentence": "...", "used_notes": [경로상 노트 번호, ...]}}"""

SENTENCE_RETRY = "JSON 형식이 올바르지 않습니다. sentence와 used_notes를 담은 JSON 객체 하나만 다시 출력하세요."


@dataclass
class ComposedSentence:
    leaf_id: int
    text: str
    used_notes: list[int] = field(default_factory=list)
    fallback: bool = False
    cached: bool = False


def _parse_sentence(obj: Optional[dict], max_chars: int) -> Optional[dict]:
    if not obj or not isinstance(obj.get("sentence"), str) or not obj["sentence"].strip():
        return None
    used = obj.get("used_notes", [])
    if not isinstance(used, list):
        used = []
    used_ints = [int(u) for u in used if isinstance(u, (int, float)) and not isinstance(u, bool)]
    return {"sentence": obj["sentence"].strip()[:max_chars], "used_notes": used_ints}


def _fallback_sentence(path: list[Node], max_chars: int) -> str:
    """경로의 다리들을 이은 기계적 문장(폴백)."""
    parts = [path[0].title]
    for node in path[1:]:
        kw = node.bridge_term or "?"
        parts.append(f"({kw})")
        parts.append(node.title)
    return " → ".join(parts)[:max_chars]


def _sentence_cache_key(model_name: str, path: list[Node], notes_by_path: dict[str, Note],
                         input_keywords: list[str], output_keywords: list[str]) -> str:
    note_hashes = [notes_by_path[n.note_path].content_hash if n.note_path in notes_by_path else "" for n in path]
    bridges = [n.bridge_term for n in path[1:]]
    return make_key(
        "compose_sentence", COMPOSE_VERSION, model_name, note_hashes, bridges,
        sorted(input_keywords), sorted(output_keywords),
    )


def _note_material(node: Node, notes_by_path: dict[str, Note], searcher: Searcher, chars: int = 300) -> str:
    note = notes_by_path.get(node.note_path)
    if note is None:
        return node.title
    parts: list[str] = []
    total = 0
    for c in searcher.chunks:
        if c["note_path"] != node.note_path:
            continue
        piece = c["text"]
        if parts and total + len(piece) > chars:
            break
        parts.append(piece[:chars])
        total += min(len(piece), chars)
    return "\n".join(parts)[:chars] if parts else note.body[:chars]


def generate_sentence(
    leaf_path: list[Node],
    input_keywords: list[str],
    output_keywords: list[str],
    llm: Optional[JSONChat],
    cache: JsonCache,
    searcher: Searcher,
    notes_by_path: dict[str, Note],
    max_chars: int = 140,
    max_retries: int = 2,
) -> ComposedSentence:
    """경로(leaf_path, 루트부터 잎까지) 하나에 대한 문장을 만든다."""
    leaf_id = leaf_path[-1].id
    key = _sentence_cache_key(
        llm.model_name if llm else "none", leaf_path, notes_by_path, input_keywords, output_keywords,
    )
    hit = cache.get(key)
    if isinstance(hit, dict) and isinstance(hit.get("sentence"), str):
        return ComposedSentence(leaf_id, hit["sentence"], hit.get("used_notes", []), fallback=False, cached=True)

    if llm is not None:
        route_lines = []
        for i, node in enumerate(leaf_path, 1):
            material = _note_material(node, notes_by_path, searcher)
            route_lines.append(f"{i}. 제목: {node.title}\n{material}")
            if node.bridge_term:
                bridge_desc = node.bridge_text or f"키워드 '{node.bridge_term}'로 이어짐"
                route_lines.append(f"   -- 다리({node.bridge_term}): {bridge_desc} -->")
        user = (
            f"[입력 키워드]\n{', '.join(input_keywords)}\n\n"
            f"[아웃풋 키워드]\n{', '.join(output_keywords)}\n\n"
            f"[경로]\n" + "\n".join(route_lines)
        )
        messages = [
            {"role": "system", "content": SENTENCE_SYSTEM.format(max_chars=max_chars)},
            {"role": "user", "content": user},
        ]
        parsed, _raw, _n_calls = chat_json(
            llm, messages, lambda obj: _parse_sentence(obj, max_chars), SENTENCE_RETRY, max_retries=max_retries,
        )
        if parsed is not None:
            cache.set(key, parsed)
            return ComposedSentence(leaf_id, parsed["sentence"], parsed["used_notes"], fallback=False)

    # 폴백: 캐시하지 않는다
    return ComposedSentence(leaf_id, _fallback_sentence(leaf_path, max_chars), [], fallback=True)


# ---------------------------------------------------------------- 다리 확인 (라벨만, 버리지 않음)
@dataclass
class BridgeCheck:
    term: str
    status: str                 # "확인됨" | "약함"


def _norm_contains(haystack: str, needle: str) -> bool:
    def norm(s: str) -> str:
        return re.sub(r"\s+", "", s).lower()
    h, n = norm(haystack), norm(needle)
    return bool(n) and n in h


def check_bridges(
    leaf_path: list[Node],
    searcher: Searcher,
    notes_by_path: dict[str, Note],
    min_cos: float = 0.35,
) -> list[BridgeCheck]:
    """각 간선의 다리 키워드가 부모 노트 본문에 포함되거나, 자식 노트 최근접 청크와 코사인이 min_cos 이상이면 확인됨."""
    checks: list[BridgeCheck] = []
    for parent, child in zip(leaf_path, leaf_path[1:]):
        term = child.bridge_term or ""
        parent_note = notes_by_path.get(parent.note_path)
        in_body = bool(parent_note) and _norm_contains(parent_note.body, term)
        ok = in_body
        if not ok and term:
            kw_vec = searcher.embed_text(term)
            best_cos = -1.0
            for c in searcher.chunks:
                if c["note_path"] != child.note_path:
                    continue
                v = searcher.embed_text(c["text"][:200])
                best_cos = max(best_cos, float(v @ kw_vec))
            ok = best_cos >= min_cos
        checks.append(BridgeCheck(term=term, status="확인됨" if ok else "약함"))
    return checks


def reflect_count(sentence: str, leaf_path: list[Node]) -> int:
    """문장에 경로 노트의 키워드(다리 term)가 몇 개 등장하는지(경로 반영도)."""
    terms = [n.bridge_term for n in leaf_path if n.bridge_term]
    s_norm = re.sub(r"\s+", "", sentence).lower()
    return sum(1 for t in terms if re.sub(r"\s+", "", t).lower() in s_norm)


# ---------------------------------------------------------------- 계층 정렬
ORDER_SYSTEM = """당신은 문장을 "말이 되는 순서"로 정렬하는 도우미입니다.
아래 번호가 매겨진 항목들을 자연스러운 흐름이 되도록 순서를 다시 매기세요(개수는 그대로, 생략/중복 금지).
JSON 객체 하나만 출력하세요: {"order": [번호, 번호, ...]}"""

ORDER_RETRY = "JSON 형식이 올바르지 않거나 순열이 아닙니다. 입력 번호를 모두 한 번씩만 사용한 순서를 JSON으로 다시 출력하세요."


@dataclass
class OrderGroup:
    """한 그룹(형제들)의 정렬 결과. items는 하위 그룹(재귀) 또는 leaf_id(정수)."""
    items: list
    ordering_fallback: bool = False


def _parse_order(obj: Optional[dict], n: int) -> Optional[list[int]]:
    if not obj or not isinstance(obj.get("order"), list):
        return None
    try:
        order = [int(x) for x in obj["order"]]
    except (TypeError, ValueError):
        return None
    if sorted(order) != list(range(1, n + 1)):
        return None
    return order


def _order_cache_key(model_name: str, summaries: list[str]) -> str:
    return make_key("order", ORDER_VERSION, model_name, summaries)


def _llm_order(
    summaries: list[str], llm: Optional[JSONChat], cache: JsonCache, max_retries: int,
) -> tuple[list[int], bool]:
    """summaries(1-based로 보여줄 설명들)를 보고 순서(0-based 인덱스 리스트)를 정한다. (순서, ordering_fallback)."""
    n = len(summaries)
    if n <= 1:
        return list(range(n)), False
    if llm is None:
        return list(range(n)), False
    key = _order_cache_key(llm.model_name, summaries)
    hit = cache.get(key)
    if isinstance(hit, list) and sorted(hit) == list(range(1, n + 1)):
        return [i - 1 for i in hit], False

    user = "\n\n".join(f"{i+1}. {s}" for i, s in enumerate(summaries))
    messages = [{"role": "system", "content": ORDER_SYSTEM}, {"role": "user", "content": user}]
    parsed, _raw, _n_calls = chat_json(
        llm, messages, lambda obj: _parse_order(obj, n), ORDER_RETRY, max_retries=max_retries,
    )
    if parsed is None:
        return list(range(n)), True              # 원래 순서 유지 + ordering_fallback
    cache.set(key, parsed)
    return [i - 1 for i in parsed], False


def _group_summary(node_items: list, sentences_by_leaf: dict[int, ComposedSentence]) -> str:
    """정렬된 하위 그룹의 "첫 문장 + 마지막 문장"을 요약으로 쓴다(리프 1개면 그 문장)."""
    leaf_ids = _flatten_leaf_ids(node_items)
    if not leaf_ids:
        return ""
    first = sentences_by_leaf[leaf_ids[0]].text
    last = sentences_by_leaf[leaf_ids[-1]].text
    return first if first == last else f"{first} ... {last}"


def _flatten_leaf_ids(items: list) -> list[int]:
    out: list[int] = []
    for it in items:
        if isinstance(it, OrderGroup):
            out.extend(_flatten_leaf_ids(it.items))
        else:
            out.append(it)
    return out


def order_sentences(
    tree: WalkResult,
    sentences: list[ComposedSentence],
    llm: Optional[JSONChat],
    cache: JsonCache,
    max_retries: int = 2,
) -> OrderGroup:
    """트리를 따라 아래에서 위로: 형제 잎 -> 한 레벨 위 형제 그룹 -> ... -> 루트까지 정렬한다.

    반환: 최상위 OrderGroup. items는 재귀적으로 OrderGroup 또는 leaf_id(정수)를 담는다.
    문장 자체는 수정/삭제하지 않는다.
    """
    by_leaf = {s.leaf_id: s for s in sentences}
    leaf_ids = [s.leaf_id for s in sentences]

    # 현재 레벨의 "그룹 아이템"들: 처음엔 잎(leaf_id, 정수) 각각이 하나의 아이템
    current: dict[int, list] = {}         # parent_id -> [item, ...] (item은 leaf_id 또는 OrderGroup)
    for leaf_id in leaf_ids:
        parent_id = tree.nodes[leaf_id].parent_id
        current.setdefault(parent_id, []).append(leaf_id)

    def order_group_items(items: list) -> OrderGroup:
        summaries = [
            by_leaf[it].text if not isinstance(it, OrderGroup) else _group_summary(it.items, by_leaf)
            for it in items
        ]
        order, fallback = _llm_order(summaries, llm, cache, max_retries)
        return OrderGroup(items=[items[i] for i in order], ordering_fallback=fallback)

    # 잎 레벨: 형제 잎들을 정렬
    level_groups: dict[int, OrderGroup] = {
        parent_id: order_group_items(items) for parent_id, items in current.items()
    }

    # 한 레벨씩 위로: 그룹을 그 부모(조부모)별로 묶어 다시 정렬
    while True:
        parent_ids = list(level_groups.keys())
        if parent_ids == [None]:
            break
        by_grandparent: dict[Optional[int], list] = {}
        for pid in parent_ids:
            grandparent = tree.nodes[pid].parent_id if pid is not None else None
            by_grandparent.setdefault(grandparent, []).append(level_groups[pid])
        level_groups = {gp: order_group_items(items) for gp, items in by_grandparent.items()}
        if list(level_groups.keys()) == [None]:
            break

    return level_groups[None]


def flatten_order(group: OrderGroup) -> list[int]:
    """OrderGroup 트리를 최종 leaf_id 순서(리스트)로 평탄화한다."""
    return _flatten_leaf_ids(group.items)


# ---------------------------------------------------------------- 결과 묶음 / 전체 실행
class ComposeCancelled(Exception):
    """compose_all 진행 중 취소 플래그가 설정되어 중단되었음을 알린다."""


class _CountingChat:
    """내부 llm을 감싸 호출 횟수를 센다 (compose_all 통계용, 스레드 안전). cli.py의 동명 헬퍼와 같은 역할."""

    def __init__(self, inner: JSONChat) -> None:
        self._inner = inner
        self.model_name = inner.model_name
        self.n_calls = 0
        self._lock = threading.Lock()

    def chat(self, messages: list[dict], json_mode: bool = False) -> str:
        with self._lock:
            self.n_calls += 1
        return self._inner.chat(messages, json_mode=json_mode)


@dataclass
class LeafResult:
    leaf_id: int
    sentence: ComposedSentence
    path: list[Node]
    bridges: list[BridgeCheck]
    reflect: int
    weak_bridges: int


@dataclass
class ComposeStats:
    llm_calls: int = 0
    cache_hits: int = 0
    fallbacks: int = 0


@dataclass
class ComposeResult:
    leaves: dict[int, LeafResult]
    order: OrderGroup
    ordered_leaf_ids: list[int]
    stats: ComposeStats = field(default_factory=ComposeStats)


def compose_all(
    walk_result: WalkResult,
    searcher: Searcher,
    notes_by_path: dict[str, Note],
    llm: Optional[JSONChat],
    sentence_cache: JsonCache,
    order_cache: JsonCache,
    input_keywords: list[str],
    output_keywords: list[str],
    max_chars: int = 140,
    bridge_min_cos: float = 0.35,
    max_retries: int = 2,
    order_retries: int = 2,
    workers: int = 1,
    progress: Optional[Callable[[str, int, int], None]] = None,
    cancel: Optional[threading.Event] = None,
) -> ComposeResult:
    """잎마다 문장을 만들고(다리 확인 포함), 트리를 따라 정렬한다."""
    def _check_cancel() -> None:
        if cancel is not None and cancel.is_set():
            raise ComposeCancelled()

    counting_llm = _CountingChat(llm) if llm is not None else None
    leaf_ids = list(walk_result.leaves)
    paths = {lid: walk_result.path_to(lid) for lid in leaf_ids}
    stats = ComposeStats()

    def work(lid: int) -> LeafResult:
        path = paths[lid]
        sent = generate_sentence(
            path, input_keywords, output_keywords, counting_llm, sentence_cache, searcher, notes_by_path,
            max_chars, max_retries,
        )
        bridges = check_bridges(path, searcher, notes_by_path, bridge_min_cos)
        weak = sum(1 for b in bridges if b.status == "약함")
        reflect = reflect_count(sent.text, path)
        return LeafResult(lid, sent, path, bridges, reflect, weak)

    results: dict[int, LeafResult] = {}
    done = 0
    total = len(leaf_ids)
    if workers <= 1:
        for lid in leaf_ids:
            _check_cancel()
            results[lid] = work(lid)
            done += 1
            if progress:
                progress("compose", done, total)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = {ex.submit(work, lid): lid for lid in leaf_ids}
            for fut in futures:
                _check_cancel()
                lid = futures[fut]
                results[lid] = fut.result()
                done += 1
                if progress:
                    progress("compose", done, total)

    for r in results.values():
        if r.sentence.fallback:
            stats.fallbacks += 1
        elif r.sentence.cached:
            stats.cache_hits += 1

    _check_cancel()
    sentences = [results[lid].sentence for lid in leaf_ids]
    order = order_sentences(walk_result, sentences, counting_llm, order_cache, order_retries)
    ordered_ids = flatten_order(order)

    if progress:
        progress("order", total, total)

    stats.llm_calls = counting_llm.n_calls if counting_llm is not None else 0
    return ComposeResult(leaves=results, order=order, ordered_leaf_ids=ordered_ids, stats=stats)
