import json

import httpx
import pytest

from dtwin.llm import LLMError, OllamaChat


def client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_chat_success_and_payload():
    seen = {}
    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "  답변입니다 [1]  "}})
    llm = OllamaChat(model="m", temperature=0.1, num_ctx=4096, client=client(handler))
    out = llm.chat([{"role": "user", "content": "hi"}])
    assert out == "답변입니다 [1]"
    assert seen["model"] == "m" and seen["stream"] is False
    assert seen["options"] == {"temperature": 0.1, "num_ctx": 4096}


def test_404_message():
    llm = OllamaChat(model="qwen2.5:7b", client=client(lambda r: httpx.Response(404, json={})))
    with pytest.raises(LLMError, match="ollama pull qwen2.5:7b"):
        llm.chat([])


def test_connect_error_message():
    def handler(req):
        raise httpx.ConnectError("x", request=req)
    with pytest.raises(LLMError, match="연결할 수 없습니다"):
        OllamaChat(client=client(handler)).chat([])


def test_retry_then_success_and_exhaust():
    n = {"c": 0}
    def flaky(req):
        n["c"] += 1
        if n["c"] == 1:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"message": {"content": "ok"}})
    sleeps = []
    assert OllamaChat(client=client(flaky), sleep=sleeps.append).chat([]) == "ok" and sleeps == [1]
    with pytest.raises(LLMError, match="2회"):
        OllamaChat(client=client(lambda r: httpx.Response(500, text="x")), sleep=lambda s: None).chat([])


def test_bad_format():
    with pytest.raises(LLMError, match="형식"):
        OllamaChat(client=client(lambda r: httpx.Response(200, json={"foo": 1}))).chat([])


def test_json_mode_and_seed_in_payload():
    seen = {}
    def handler(req):
        seen.update(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": "{}"}})
    OllamaChat(seed=7, client=client(handler)).chat([], json_mode=True)
    assert seen["format"] == "json" and seen["options"]["seed"] == 7
    seen.clear()
    OllamaChat(client=client(handler)).chat([])
    assert "format" not in seen and "seed" not in seen["options"]
