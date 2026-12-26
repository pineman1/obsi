"""jsonl 기반 캐시와 캐시 키 생성.

sieve.py(5단계)에서 쓰던 JsonCache/make_key를 이 파일로 옮겼다.
새 모듈(keywords.py 등)은 여기서 바로 import하고, sieve.py는 하위 호환을 위해 재노출한다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional


class JsonCache:
    """append-only jsonl 캐시. path=None이면 메모리에만 둔다(디스크 기록 없음)."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = Path(path) if path else None
        self._data: dict[str, object] = {}
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                    self._data[rec["k"]] = rec["v"]
                except (ValueError, KeyError, TypeError):
                    continue            # 중간에 끊긴 줄은 무시

    def get(self, key: str):
        return self._data.get(key)

    def set(self, key: str, value) -> None:
        self._data[key] = value
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "v": value}, ensure_ascii=False) + "\n")


def make_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
