import httpx
import numpy as np
import pytest

from dtwin.embedder import EmbedError, HashEmbedder, OllamaEmbedder, l2_normalize


def make_client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def ok_handler(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        import json
        body = json.loads(request.content)
        calls.append(body)
        embs = [[float(len(t)), 1.0, 2.0] for t in body["input"]]
        return httpx.Response(200, json={"model": body["model"], "embeddings": embs})
    return handler


def test_l2_normalize():
    v = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]]))
    assert np.allclose(np.linalg.norm(v[0]), 1.0)
    assert np.allclose(v[1], 0.0)            # 영벡터는 그대로(0 나눗셈 방지)
    assert v.dtype == np.float32


def test_batching_and_normalization():
    calls: list = []
    emb = OllamaEmbedder(batch_size=2, client=make_client(ok_handler(calls)))
    progress: list = []
    out = emb.embed(["a", "bb", "ccc", "dddd", "eeeee"], lambda d, t: progress.append((d, t)))
    assert out.shape == (5, 3)
    assert len(calls) == 3                      # 2 + 2 + 1
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)
    assert progress[-1] == (5, 5)
    assert calls[0]["model"] == "bge-m3"


def test_empty_input_makes_no_request():
    calls: list = []
    emb = OllamaEmbedder(client=make_client(ok_handler(calls)))
    assert emb.embed([]).shape[0] == 0 and calls == []


def test_model_not_found_message():
    emb = OllamaEmbedder(client=make_client(lambda r: httpx.Response(404, json={"error": "x"})))
    with pytest.raises(EmbedError, match="ollama pull bge-m3"):
        emb.embed(["a"])


def test_connect_error_message():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)
    emb = OllamaEmbedder(client=make_client(handler))
    with pytest.raises(EmbedError, match="연결할 수 없습니다"):
        emb.embed(["a"])


def test_retry_then_success():
    state = {"n": 0}
    def handler(request):
        state["n"] += 1
        if state["n"] < 3:
            return httpx.Response(500, text="boom")
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0]]})
    sleeps: list = []
    emb = OllamaEmbedder(client=make_client(handler), sleep=sleeps.append)
    out = emb.embed(["a"])
    assert out.shape == (1, 2) and state["n"] == 3 and sleeps == [1, 2]


def test_retry_exhausted():
    emb = OllamaEmbedder(client=make_client(lambda r: httpx.Response(500, text="boom")),
                         sleep=lambda s: None)
    with pytest.raises(EmbedError, match="3회"):
        emb.embed(["a"])


def test_count_mismatch():
    emb = OllamaEmbedder(client=make_client(lambda r: httpx.Response(200, json={"embeddings": [[1.0]]})))
    with pytest.raises(EmbedError, match="개수"):
        emb.embed(["a", "b"])


def test_hash_embedder_deterministic_and_normalized():
    e = HashEmbedder(dim=32)
    a, b = e.embed(["같은 문장", "같은 문장"]), e.embed(["다른 문장"])
    assert np.allclose(a[0], a[1])
    assert not np.allclose(a[0], b[0])
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-6)
