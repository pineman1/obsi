"""옵시디언 볼트 로더."""
from __future__ import annotations

import hashlib
import os
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Optional

import yaml

from .config import Config
from .models import LoadResult, Note, SkippedNote

# 폴더 이름 맨 앞의 두 자리 번호 ("11 Major", "22_health", "00" 등). 세 자리 이상 숫자는 제외.
FOLDER_NUM_RE = re.compile(r"^(\d{2})(?!\d)")

_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n(?:(.*?)\r?\n)?---[ \t]*(?:\r?\n|\Z)", re.DOTALL
)
_FENCED_CODE_RE = re.compile(r"```.*?(?:```|\Z)|~~~.*?(?:~~~|\Z)", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
_WIKILINK_RE = re.compile(r"!?\[\[([^\[\]\n]+?)\]\]")
_COMMENT_RE = re.compile(
    r"^[ \t]*(?:[-*>][ \t]*)?(?:내가\s*느낀\s*한\s*줄\s*)?코멘트[ \t]*[:：][ \t]*(.+?)[ \t]*$",
    re.MULTILINE,
)
_FALSE_STRINGS = {"false", "no", "n", "off", "0", "거짓"}


# ---------------------------------------------------------------- 폴더 번호
def extract_folder_number(name: str) -> Optional[str]:
    """폴더 이름에서 맨 앞 두 자리 번호를 추출. 없으면 None."""
    m = FOLDER_NUM_RE.match(name.strip())
    return m.group(1) if m else None


def folder_numbers(dir_parts: tuple[str, ...]) -> tuple[Optional[str], Optional[str]]:
    """(top_folder, slot_folder). 루트 직속 노트이면 (None, None)."""
    top = extract_folder_number(dir_parts[0]) if len(dir_parts) >= 1 else None
    slot = extract_folder_number(dir_parts[1]) if len(dir_parts) >= 2 else None
    return top, slot


# ---------------------------------------------------------------- 파싱 헬퍼
def extract_wikilinks(text: str) -> list[str]:
    """[[노트]], [[노트|별칭]], [[노트#헤딩]] -> 노트명. 코드 블록 안은 무시, 중복 제거(순서 유지)."""
    text = _FENCED_CODE_RE.sub("", text)
    text = _INLINE_CODE_RE.sub("", text)
    seen: dict[str, None] = {}
    for m in _WIKILINK_RE.finditer(text):
        target = m.group(1).split("|", 1)[0].split("#", 1)[0].strip()
        if target:
            seen.setdefault(target, None)
    return list(seen)


def split_frontmatter(text: str) -> tuple[dict[str, Any], str, bool, list[str]]:
    """(meta, body, has_frontmatter, warnings). 깨져도 예외를 던지지 않는다."""
    warnings: list[str] = []
    text = text.lstrip("\ufeff")
    m = _FRONTMATTER_RE.match(text)
    if not m:
        return {}, text, False, warnings
    body = text[m.end():]
    try:
        meta = yaml.safe_load(m.group(1) or "")
    except yaml.YAMLError:
        warnings.append("frontmatter_parse_error")
        return {}, body, False, warnings
    if meta is None:
        return {}, body, False, warnings
    if not isinstance(meta, dict):
        warnings.append("frontmatter_not_a_mapping")
        return {}, body, False, warnings
    return meta, body, True, warnings


def _parse_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() not in _FALSE_STRINGS
    return default


def _to_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    s = str(value).strip()
    return s or None


def _extract_comment(meta: dict[str, Any], body: str) -> Optional[str]:
    c = _to_str(meta.get("comment"))
    if c:
        return c
    m = _COMMENT_RE.search(body)
    return m.group(1).strip() if m else None


def _decode(raw: bytes) -> tuple[str, list[str]]:
    try:
        return raw.decode("utf-8-sig"), []
    except UnicodeDecodeError:
        pass
    try:
        return raw.decode("cp949"), ["decoded_as_cp949"]
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace"), ["decode_errors_replaced"]


# ---------------------------------------------------------------- 로더
def _iter_md_files(root: Path):
    """숨김 폴더(.obsidian 등)/숨김 파일을 제외한 .md 파일을 정렬된 순서로 순회."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for fn in sorted(filenames):
            if fn.startswith(".") or not fn.lower().endswith(".md"):
                continue
            yield Path(dirpath) / fn


def load_vault(config: Config) -> LoadResult:
    root = Path(config.vault_path)
    excluded = set(config.exclude_folders)
    result = LoadResult()

    for fpath in _iter_md_files(root):
        result.total_md += 1
        rel = fpath.relative_to(root)
        rel_str = rel.as_posix()
        dir_parts = rel.parts[:-1]

        # (b) 제외 폴더는 파일 내용을 읽기 전에 걸러낸다 (민감 영역을 아예 열지 않음)
        hit = next(
            (n for n in (extract_folder_number(p) for p in dir_parts) if n in excluded),
            None,
        )
        if hit is not None:
            result.skipped.append(
                SkippedNote(path=rel_str, reason="excluded_folder", detail=hit)
            )
            continue

        try:
            raw = fpath.read_bytes()
        except OSError as e:
            result.skipped.append(
                SkippedNote(path=rel_str, reason="read_error", detail=str(e))
            )
            continue

        text, warnings = _decode(raw)
        meta, body, has_fm, fm_warnings = split_frontmatter(text)
        warnings += fm_warnings

        # (a) rag: false
        if not _parse_bool(meta.get("rag"), default=True):
            result.skipped.append(SkippedNote(path=rel_str, reason="rag_false"))
            continue
        # (c) 빈 본문
        if not body.strip():
            result.skipped.append(SkippedNote(path=rel_str, reason="empty_body"))
            continue

        top, slot = folder_numbers(dir_parts)
        result.notes.append(
            Note(
                path=rel_str,
                title=fpath.stem,
                body=body,
                date=_to_str(meta.get("date")),
                category=_to_str(meta.get("category")),
                status=_to_str(meta.get("status")),
                rag=True,
                top_folder=top,
                slot_folder=slot,
                wikilinks=extract_wikilinks(body),
                comment=_extract_comment(meta, body),
                content_hash=hashlib.sha256(raw).hexdigest(),
                has_frontmatter=has_fm,
                warnings=warnings,
            )
        )
    return result
