"""인덱스에서 코사인 유사도 top-k 청크를 찾는다 (벡터가 정규화되어 있으므로 내적 = 코사인)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .embedder import Embedder
from .geometry import center_vectors
from .index import load_index


class SearchError(Exception):
    """사용자에게 그대로 보여줄 검색 오류."""


@dataclass
class Hit:
    score: float
    chunk: dict

    @property
    def note_path(self) -> str:
        return self.chunk["note_path"]

    @property
    def title(self) -> str:
        return self.chunk["title"]

    @property
    def heading(self) -> str:
        return " > ".join(self.chunk.get("heading_path") or [])

    @property
    def text(self) -> str:
        return self.chunk["text"]


@dataclass
class NoteHit:
    note_path: str
    title: str
    top_folder: Optional[str]
    slot_folder: Optional[str]
    score: float
    chunk_ids: list[str]
    excerpt: str


class Searcher:
    def __init__(self, index_dir: Path, embedder: Embedder, center: bool = False) -> None:
        try:
            self.vectors, self.chunks, self.manifest = load_index(Path(index_dir))
        except FileNotFoundError as e:
            raise SearchError("인덱스가 없습니다. 먼저 `python -m dtwin.cli index` 를 실행하세요.") from e
        except ValueError as e:
            raise SearchError(f"인덱스가 손상되었습니다: {e}. `index --full` 로 다시 만드세요.") from e
        built_with = self.manifest.get("embed_model")
        if built_with != embedder.model_name:
            raise SearchError(
                f"인덱스는 '{built_with}' 모델로 만들어졌지만 검색 모델은 '{embedder.model_name}' 입니다. "
                "`index` 를 다시 실행하세요."
            )
        self.embedder = embedder
        self.center = center and len(self.chunks) > 0
        self.mean = self.vectors.mean(axis=0) if len(self.chunks) else None
        # centering: 공통 평균 성분을 뺀 뒤 재정규화한 벡터로 검색 (질문 벡터에도 같은 평균을 적용)
        self._vectors = (
            center_vectors(self.vectors, self.mean) if self.center else self.vectors
        )
        self._embed_cache: dict[str, np.ndarray] = {}

    def embed_query(self, query: str) -> np.ndarray:
        """질문을 인덱스와 같은 공간(centering 포함)의 단위벡터로 만든다."""
        q = self.embedder.embed([query])[0]
        if q.shape[0] != self.vectors.shape[1]:
            raise SearchError(
                f"질문 벡터 차원({q.shape[0]})이 인덱스 차원({self.vectors.shape[1]})과 다릅니다."
            )
        if self.center:
            q = center_vectors(q[None, :], self.mean)[0]
        return q

    def embed_text(self, text: str) -> np.ndarray:
        """embed_query와 동일하지만 같은 문자열은 메모리에 캐시해 재계산하지 않는다."""
        cached = self._embed_cache.get(text)
        if cached is not None:
            return cached
        vec = self.embed_query(text)
        self._embed_cache[text] = vec
        return vec

    @property
    def space_vectors(self) -> np.ndarray:
        """검색/항해에 쓰는 청크 벡터 (centering이 켜져 있으면 centering된 벡터)."""
        return self._vectors

    def score_all(self, query: str) -> np.ndarray:
        """질문과 모든 청크의 코사인 점수."""
        return self._vectors @ self.embed_query(query)

    def search(
        self,
        query: str,
        k: int = 6,
        max_per_note: int = 2,
        min_score: float = 0.0,
    ) -> list[Hit]:
        """점수 내림차순 top-k. 한 노트가 결과를 독점하지 않도록 노트당 max_per_note개까지만."""
        if not query.strip() or not self.chunks or k <= 0:
            return []
        scores = self.score_all(query)
        hits: list[Hit] = []
        per_note: dict[str, int] = {}
        for i in np.argsort(-scores):
            score = float(scores[i])
            if min_score > 0 and score < min_score:   # 0 이하이면 필터 없음
                break
            note = self.chunks[i]["note_path"]
            if max_per_note > 0 and per_note.get(note, 0) >= max_per_note:
                continue
            per_note[note] = per_note.get(note, 0) + 1
            hits.append(Hit(score=score, chunk=self.chunks[i]))
            if len(hits) >= k:
                break
        return hits

    def rank_notes(
        self,
        vec: np.ndarray,
        k: int,
        exclude: Optional[set[str]] = None,
        excerpt_chars: int = 600,
    ) -> list[NoteHit]:
        """노트 단위 top-k. vec은 이미 같은 공간(centering 반영)의 단위벡터여야 한다.

        노트 점수 = 그 노트 청크 점수의 최댓값. exclude에 있는 노트 경로는 제외한다.
        점수 내림차순(동점은 경로 사전순)으로 정렬하고, 발췌는 그 벡터와 가까운 청크부터
        excerpt_chars까지 이어붙인다 (sieve.stage1_candidates의 발췌 로직과 동일).
        """
        if not self.chunks or k <= 0:
            return []
        exclude = exclude or set()
        scores = self._vectors @ vec
        by_note: dict[str, list[int]] = {}
        for i, c in enumerate(self.chunks):
            if c["note_path"] in exclude:
                continue
            by_note.setdefault(c["note_path"], []).append(i)

        ranked = sorted(
            ((float(max(scores[i] for i in idxs)), path) for path, idxs in by_note.items()),
            key=lambda x: (-x[0], x[1]),
        )[:k]

        out: list[NoteHit] = []
        for best, path in ranked:
            idxs = sorted(by_note[path], key=lambda i: (-scores[i], i))
            parts: list[str] = []
            ids: list[str] = []
            total = 0
            for i in idxs:
                c = self.chunks[i]
                head = " > ".join(c.get("heading_path") or [])
                piece = (f"[{head}]\n" if head else "") + c["text"]
                if parts and total + len(piece) > excerpt_chars:
                    break
                parts.append(piece[:excerpt_chars])
                ids.append(c["chunk_id"])
                total += min(len(piece), excerpt_chars)
            first = self.chunks[idxs[0]]
            out.append(
                NoteHit(
                    note_path=path,
                    title=first["title"],
                    top_folder=first.get("top_folder"),
                    slot_folder=first.get("slot_folder"),
                    score=best,
                    chunk_ids=ids,
                    excerpt="\n\n".join(parts),
                )
            )
        return out
