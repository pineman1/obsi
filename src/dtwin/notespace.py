"""노트 단위 벡터 공간.

navigation.py(6단계)에서 쓰던 NoteSpace/build_note_space를 이 파일로 옮겼다.
navigation.py는 하위 호환을 위해 재노출한다.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .geometry import normalize
from .search import Searcher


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
