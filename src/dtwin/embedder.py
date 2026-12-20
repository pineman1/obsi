"""임베딩 백엔드. 반환 벡터는 항상 L2 정규화(‖v‖=1)된 float32."""
from __future__ import annotations

import hashlib
import time
from typing import Callable, Optional, Protocol

import httpx
import numpy as np

ProgressFn = Callable[[int, int], None]   # (완료 개수, 전체 개수)


class EmbedError(Exception):
    """사용자에게 그대로 보여줄 임베딩 오류."""


class Embedder(Protocol):
    model_name: str

    def embed(self, texts: list[str], progress: Optional[ProgressFn] = None) -> np.ndarray: ...


def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError("2차원 배열이 필요합니다.")
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (x / norms).astype(np.float32)


class OllamaEmbedder:
    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "bge-m3",
        batch_size: int = 16,
        timeout: float = 120.0,
        max_retries: int = 3,
        client: Optional[httpx.Client] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.host = host.rstrip("/")
        self.model_name = model
        self.batch_size = max(1, batch_size)
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout)
        self._sleep = sleep

    def _post_batch(self, batch: list[str]) -> list[list[float]]:
        url = f"{self.host}/api/embed"
        payload = {"model": self.model_name, "input": batch}
        last_err = "알 수 없는 오류"
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(url, json=payload)
            except httpx.ConnectError as e:
                raise EmbedError(
                    f"Ollama 서버에 연결할 수 없습니다 ({self.host}). "
                    "Ollama 앱이 실행 중인지 확인하세요 (터미널에서 `ollama serve`)."
                ) from e
            except httpx.TimeoutException:
                last_err = "응답 시간 초과"
            else:
                if resp.status_code == 404:
                    raise EmbedError(
                        f"모델 '{self.model_name}'을(를) 찾을 수 없습니다. "
                        f"`ollama pull {self.model_name}` 을 먼저 실행하세요."
                    )
                if resp.status_code == 200:
                    embs = resp.json().get("embeddings")
                    if not isinstance(embs, list) or len(embs) != len(batch):
                        raise EmbedError(
                            f"Ollama 응답의 임베딩 개수가 입력과 다릅니다 "
                            f"(입력 {len(batch)}, 응답 {0 if not isinstance(embs, list) else len(embs)})."
                        )
                    return embs
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if attempt < self.max_retries - 1:
                self._sleep(2 ** attempt)
        raise EmbedError(f"Ollama 임베딩 요청 실패 ({self.max_retries}회 시도): {last_err}")

    def embed(self, texts: list[str], progress: Optional[ProgressFn] = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._post_batch(texts[i : i + self.batch_size]))
            if progress:
                progress(min(i + self.batch_size, len(texts)), len(texts))
        return l2_normalize(np.array(out, dtype=np.float32))


class HashEmbedder:
    """테스트/드라이런용. 같은 문자열 -> 같은 벡터. 의미 정보는 없다."""

    def __init__(self, dim: int = 64, model_name: str = "fake-hash") -> None:
        self.dim = dim
        self.model_name = model_name

    def embed(self, texts: list[str], progress: Optional[ProgressFn] = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        rows = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode("utf-8")).digest()[:8], "little")
            rows.append(np.random.default_rng(seed).standard_normal(self.dim))
        if progress:
            progress(len(texts), len(texts))
        return l2_normalize(np.array(rows, dtype=np.float32))
