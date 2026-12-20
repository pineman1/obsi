"""Ollama 채팅 클라이언트 (비스트리밍)."""
from __future__ import annotations

import time
from typing import Callable, Optional

import httpx


class LLMError(Exception):
    """사용자에게 그대로 보여줄 LLM 오류."""


class OllamaChat:
    def __init__(
        self,
        host: str = "http://localhost:11434",
        model: str = "qwen2.5:7b",
        temperature: float = 0.2,
        num_ctx: int = 8192,
        timeout: float = 300.0,
        seed: Optional[int] = None,
        max_retries: int = 2,
        client: Optional[httpx.Client] = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.host = host.rstrip("/")
        self.model_name = model
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.seed = seed
        self.max_retries = max_retries
        self._client = client or httpx.Client(timeout=timeout)
        self._sleep = sleep

    def chat(self, messages: list[dict], json_mode: bool = False) -> str:
        options: dict = {"temperature": self.temperature, "num_ctx": self.num_ctx}
        if self.seed is not None:
            options["seed"] = self.seed
        payload: dict = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": options,
        }
        if json_mode:
            payload["format"] = "json"      # Ollama JSON 모드: 출력이 유효한 JSON이 되도록 강제
        url = f"{self.host}/api/chat"
        last_err = "알 수 없는 오류"
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(url, json=payload)
            except httpx.ConnectError as e:
                raise LLMError(
                    f"Ollama 서버에 연결할 수 없습니다 ({self.host}). Ollama 앱이 실행 중인지 확인하세요."
                ) from e
            except httpx.TimeoutException:
                last_err = "응답 시간 초과 (모델이 크면 llm_timeout 을 늘리세요)"
            else:
                if resp.status_code == 404:
                    raise LLMError(
                        f"모델 '{self.model_name}'을(를) 찾을 수 없습니다. "
                        f"`ollama pull {self.model_name}` 을 먼저 실행하세요."
                    )
                if resp.status_code == 200:
                    content = (resp.json().get("message") or {}).get("content")
                    if not isinstance(content, str):
                        raise LLMError("Ollama 응답 형식이 예상과 다릅니다.")
                    return content.strip()
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            if attempt < self.max_retries - 1:
                self._sleep(2 ** attempt)
        raise LLMError(f"Ollama 생성 요청 실패 ({self.max_retries}회 시도): {last_err}")
