"""인덱스에서 코사인 유사도 top-k 청크를 찾는다 (벡터가 정규화되어 있으므로 내적 = 코사인)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
