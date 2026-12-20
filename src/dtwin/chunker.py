"""노트 본문을 헤딩 단위로 나누고, 너무 길면 문단/문장 단위로 다시 나눈다.

글자 수 기준(토크나이저 불필요). bge-m3는 8192 토큰까지 받으므로 1200자 안팎이면 여유롭다.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from pydantic import BaseModel, Field

from .models import Note

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
FENCE_RE = re.compile(r"^[ \t]*(```|~~~)")
_PARA_SPLIT_RE = re.compile(r"\n[ \t]*\n")
_SENT_END = ("\n", "。", ". ", "! ", "? ", "다. ", "요. ")


@dataclass(frozen=True)
class ChunkParams:
    max_chars: int = 1200
    min_chars: int = 150
    overlap: int = 150
    clean_version: int = 1      # clean_text 규칙을 바꾸면 올린다 -> 인덱스 자동 재생성

    def __post_init__(self) -> None:
        if self.max_chars <= 0 or self.min_chars < 0 or self.overlap < 0:
            raise ValueError("chunk 파라미터는 0 이상이어야 합니다.")
        if self.overlap >= self.max_chars:
            raise ValueError("overlap은 max_chars보다 작아야 합니다.")

    def as_dict(self) -> dict:
        return asdict(self)


class Chunk(BaseModel):
    note_path: str
    title: str
    chunk_idx: int
    heading_path: list[str] = Field(default_factory=list)
    text: str
    embed_text: str
    top_folder: str | None = None
    slot_folder: str | None = None

    @property
    def chunk_id(self) -> str:
        return f"{self.note_path}#{self.chunk_idx}"


# ---------------------------------------------------------------- 텍스트 정제
_CODE_SPLIT_RE = re.compile(r"(```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z)|`[^`\n]*`)", re.DOTALL)
_IMG_EMBED_RE = re.compile(r"!\[\[[^\[\]\n]*\]\]")           # ![[Pasted image ...png]]
_MD_IMAGE_RE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")        # ![alt](url)
_WIKI_RE = re.compile(r"\[\[([^\[\]\n]+?)\]\]")
_FOOTNOTE_RE = re.compile(r"\[\d+\](?!\()")                   # [1] (마크다운 링크 [1](url) 제외)
_BLANKS_RE = re.compile(r"\n{3,}")


def _wiki_text(m: re.Match) -> str:
    inner = m.group(1)
    if "|" in inner:                      # [[노트|별칭]] -> 별칭
        return inner.split("|", 1)[1].strip()
    target, _, heading = inner.partition("#")   # [[노트#헤딩]] -> 노트
    return (target or heading).strip()


def _clean_plain(s: str) -> str:
    s = _IMG_EMBED_RE.sub("", s)
    s = _MD_IMAGE_RE.sub("", s)
    s = _WIKI_RE.sub(_wiki_text, s)
    return _FOOTNOTE_RE.sub("", s)


def clean_text(text: str) -> str:
    """임베딩/프롬프트에 방해되는 마크업 제거. 코드(블록/인라인) 안은 건드리지 않는다.

    - 이미지 임베드 제거, [[링크]] -> 글자만, 각주 번호 [1] 제거
      (각주 번호는 RAG 프롬프트의 자료 번호 [n]과 헷갈리게 만든다)
    """
    parts = _CODE_SPLIT_RE.split(text)
    for i in range(0, len(parts), 2):          # 짝수 번째 = 코드 밖
        parts[i] = _clean_plain(parts[i])
    return _BLANKS_RE.sub("\n\n", "".join(parts)).strip()


# ---------------------------------------------------------------- 섹션 분할
def split_sections(body: str) -> list[tuple[list[str], str]]:
    """헤딩 기준으로 (heading_path, text) 목록을 만든다. 코드블록 안의 # 는 헤딩이 아니다."""
    sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []
    cur: list[str] = []
    fence: str | None = None

    def flush() -> None:
        text = "\n".join(cur).strip()
        if text:
            sections.append(([t for _, t in stack], text))
        cur.clear()

    for line in body.splitlines():
        fm = FENCE_RE.match(line)
        if fm:
            marker = fm.group(1)
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            cur.append(line)
            continue
        if fence is None:
            hm = HEADING_RE.match(line)
            if hm:
                flush()
                level, title = len(hm.group(1)), hm.group(2).strip()
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, title))
                continue
        cur.append(line)
    flush()
    return sections


def merge_small(
    sections: list[tuple[list[str], str]], min_chars: int
) -> list[tuple[list[str], str]]:
    """min_chars보다 짧은 섹션은 다음 섹션과 합친다 (마지막이 짧으면 앞 섹션에 붙임)."""
    out: list[tuple[list[str], str]] = []
    buf: tuple[list[str], str] | None = None
    for hp, text in sections:
        if buf is None:
            buf = (hp, text)
        else:
            label = f"{hp[-1]}\n" if hp else ""
            buf = (buf[0], f"{buf[1]}\n\n{label}{text}")
        if len(buf[1]) >= min_chars:
            out.append(buf)
            buf = None
    if buf is not None:
        if out:
            out[-1] = (out[-1][0], f"{out[-1][1]}\n\n{buf[1]}")
        else:
            out.append(buf)
    return out


# ---------------------------------------------------------------- 길이 분할
def _hard_split(text: str, p: ChunkParams) -> list[str]:
    pieces: list[str] = []
    n, start = len(text), 0
    while start < n:
        end = min(start + p.max_chars, n)
        if end < n:
            window_start = start + p.max_chars // 2
            cut = max((text.rfind(s, window_start, end) + len(s) for s in _SENT_END
                       if text.rfind(s, window_start, end) != -1), default=-1)
            if cut > start:
                end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= n:
            break
        start = max(start + 1, end - p.overlap)
    return pieces


def split_long(text: str, p: ChunkParams) -> list[str]:
    if len(text) <= p.max_chars:
        return [text]
    pieces: list[str] = []
    cur = ""
    for para in _PARA_SPLIT_RE.split(text):
        if len(para) > p.max_chars:
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.extend(_hard_split(para, p))
            continue
        cand = para if not cur else f"{cur}\n\n{para}"
        if len(cand) <= p.max_chars:
            cur = cand
        else:
            pieces.append(cur)
            cur = para
    if cur:
        pieces.append(cur)
    return pieces


# ---------------------------------------------------------------- 노트 -> 청크
def build_embed_text(
    title: str, heading_path: list[str], text: str, comment: str | None = None
) -> str:
    """임베딩에 넣는 문자열: 제목 > 헤딩 경로 / (코멘트) / 본문. 문맥을 청크에 붙여준다."""
    head = title if not heading_path else f"{title} > {' > '.join(heading_path)}"
    parts = [head]
    if comment:
        parts.append(f"코멘트: {comment}")
    parts.append(text)
    return "\n".join(parts)


def chunk_note(note: Note, params: ChunkParams) -> list[Chunk]:
    body = clean_text(note.body)
    sections = split_sections(body)
    if not sections and body.strip():           # 헤딩만 있는 노트
        sections = [([], body.strip())]
    sections = merge_small(sections, params.min_chars)

    chunks: list[Chunk] = []
    for hp, text in sections:
        for piece in split_long(text, params):
            chunks.append(
                Chunk(
                    note_path=note.path,
                    title=note.title,
                    chunk_idx=len(chunks),
                    heading_path=hp,
                    text=piece,
                    embed_text=build_embed_text(note.title, hp, piece, note.comment),
                    top_folder=note.top_folder,
                    slot_folder=note.slot_folder,
                )
            )
    return chunks
