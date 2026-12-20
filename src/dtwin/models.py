"""데이터 모델."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class Note(BaseModel):
    path: str                       # 볼트 기준 상대경로 (슬래시 통일)
    title: str                      # 파일명(확장자 제외)
    body: str                       # frontmatter 제외 본문
    date: Optional[str] = None
    category: Optional[str] = None
    status: Optional[str] = None    # raw / draft / evergreen (검증하지 않고 원문 유지)
    rag: bool = True
    top_folder: Optional[str] = None    # 예: "10"
    slot_folder: Optional[str] = None   # 예: "11" (없으면 None)
    wikilinks: list[str] = Field(default_factory=list)
    comment: Optional[str] = None       # "내가 느낀 한 줄 코멘트"
    content_hash: str                   # 파일 원문 바이트의 sha256
    has_frontmatter: bool = False
    warnings: list[str] = Field(default_factory=list)

    @property
    def domain(self) -> Optional[str]:
        """탐험 페널티에서 '다른 폴더' 판단에 쓰는 도메인 = 최상위 폴더 번호."""
        return self.top_folder


class SkippedNote(BaseModel):
    path: str
    reason: str                     # rag_false / excluded_folder / empty_body / read_error
    detail: Optional[str] = None


class LoadResult(BaseModel):
    total_md: int = 0
    notes: list[Note] = Field(default_factory=list)
    skipped: list[SkippedNote] = Field(default_factory=list)
