"""LLM 응답에서 JSON을 꺼내고, 실패하면 교정 메시지로 재시도하는 공용 유틸.

sieve.py(5단계)에서 쓰던 extract_json을 이 파일로 옮기고, 재시도 루프를 공용 함수(chat_json)로 뽑았다.
sieve.py는 하위 호환을 위해 extract_json을 재노출한다.
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional, Protocol


class JSONChat(Protocol):
    model_name: str

    def chat(self, messages: list[dict], json_mode: bool = False) -> str: ...


def extract_json(text: str) -> Optional[dict]:
    """코드펜스나 앞뒤 잡담이 붙어도 첫 번째 JSON 객체를 꺼낸다. 실패하면 None."""
    t = re.sub(r"^```(?:json)?\s*", "", text.strip(), flags=re.I)
    t = re.sub(r"\s*```$", "", t)
    try:
        obj = json.loads(t)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    start = t.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(t[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except ValueError:
                        pass
                    break
        start = t.find("{", start + 1)
    return None


def chat_json(
    llm: JSONChat,
    messages: list[dict],
    parse: Callable[[Optional[dict]], Optional[Any]],
    retry_message: str,
    max_retries: int = 2,
) -> tuple[Optional[Any], str, int]:
    """llm.chat(JSON 모드)을 호출하고 parse(extract_json(raw))가 성공할 때까지 재시도한다.

    (결과, 마지막 raw 응답, 호출 횟수)를 돌려준다. parse가 계속 None이면 결과는 None이다.
    """
    msgs = list(messages)
    n_calls = 0
    raw = ""
    for attempt in range(max_retries + 1):
        raw = llm.chat(msgs, json_mode=True)
        n_calls += 1
        parsed = parse(extract_json(raw))
        if parsed is not None:
            return parsed, raw, n_calls
        if attempt < max_retries:
            msgs = msgs + [
                {"role": "assistant", "content": raw},
                {"role": "user", "content": retry_message},
            ]
    return None, raw, n_calls
