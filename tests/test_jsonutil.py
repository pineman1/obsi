import json

from dtwin.jsonutil import chat_json, extract_json


class ScriptedChat:
    """미리 정해진 응답을 순서대로 돌려준다. 마지막 응답은 반복."""
    model_name = "fake"

    def __init__(self, *replies):
        self.replies, self.calls = list(replies), []

    def chat(self, messages, json_mode=False):
        self.calls.append((messages, json_mode))
        i = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[i]


def test_extract_json_variants():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('설명입니다. {"a": {"b": 2}} 끝') == {"a": {"b": 2}}
    assert extract_json('{"a": "중괄호 } 포함"}') == {"a": "중괄호 } 포함"}
    assert extract_json('앞 {깨진 json 뒤 {"ok": true}') == {"ok": True}
    assert extract_json("JSON 없음") is None
    assert extract_json("[1, 2]") is None


def _parse_name(obj):
    if not obj or "name" not in obj:
        return None
    return obj["name"]


def test_chat_json_success_first_try():
    llm = ScriptedChat(json.dumps({"name": "alpha"}))
    messages = [{"role": "user", "content": "q"}]
    result, raw, n_calls = chat_json(llm, messages, _parse_name, "다시 출력하세요")
    assert result == "alpha" and n_calls == 1 and raw == json.dumps({"name": "alpha"})
    assert llm.calls[0][0] == messages and llm.calls[0][1] is True


def test_chat_json_retries_then_succeeds_and_appends_retry_message():
    llm = ScriptedChat("이건 JSON이 아님", json.dumps({"name": "beta"}))
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "q"}]
    result, raw, n_calls = chat_json(llm, messages, _parse_name, "형식이 틀렸습니다, 다시 출력하세요")
    assert result == "beta" and n_calls == 2
    assert len(llm.calls) == 2
    second_messages = llm.calls[1][0]
    assert second_messages[:2] == messages
    assert second_messages[2] == {"role": "assistant", "content": "이건 JSON이 아님"}
    assert second_messages[3] == {"role": "user", "content": "형식이 틀렸습니다, 다시 출력하세요"}


def test_chat_json_fails_after_max_retries_returns_none():
    llm = ScriptedChat("쓰레기1", "쓰레기2", "쓰레기3")
    messages = [{"role": "user", "content": "q"}]
    result, raw, n_calls = chat_json(llm, messages, _parse_name, "재시도", max_retries=2)
    assert result is None and n_calls == 3 and raw == "쓰레기3"
    assert len(llm.calls) == 3


def test_chat_json_zero_retries_calls_once():
    llm = ScriptedChat("쓰레기")
    result, raw, n_calls = chat_json(llm, [{"role": "user", "content": "q"}], _parse_name, "재시도", max_retries=0)
    assert result is None and n_calls == 1 and len(llm.calls) == 1


def test_chat_json_does_not_mutate_input_messages():
    llm = ScriptedChat("이건 JSON이 아님", json.dumps({"name": "gamma"}))
    messages = [{"role": "user", "content": "q"}]
    original = [dict(m) for m in messages]
    chat_json(llm, messages, _parse_name, "재시도")
    assert messages == original
