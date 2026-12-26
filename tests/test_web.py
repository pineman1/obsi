import time
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient

from dtwin.llm import LLMError
from dtwin.search import SearchError
from dtwin.walk import WalkCancelled
from dtwin.web import app as web_app
from dtwin.web import pipeline
from dtwin.web.pipeline import PipelineOutput, RunRequest, estimate, obsidian_uri, run_pipeline


# ---------------------------------------------------------------- 요청 검증
def test_request_validation_keywords_count_length_duplicate():
    r = RunRequest(input_keywords=["PID", " PID ", "안정성"], output_keywords=["새 아이디어"])
    assert r.input_keywords == ["PID", "안정성"]            # 중복(공백·대소문자 무시) 제거

    for bad in (
        dict(input_keywords=[], output_keywords=["x"]),
        dict(input_keywords=["a", "b", "c", "d", "e", "f"], output_keywords=["x"]),
        dict(input_keywords=["x" * 41], output_keywords=["x"]),
        dict(input_keywords=["x"], output_keywords=[]),
    ):
        with pytest.raises(ValueError):
            RunRequest(**bad)


def test_request_validation_n0_r_depth_ranges():
    RunRequest(input_keywords=["a"], output_keywords=["b"], n0=1, r=2, depth=2)
    RunRequest(input_keywords=["a"], output_keywords=["b"], n0=4, r=4, depth=5)
    for bad in (
        dict(n0=0), dict(n0=5), dict(r=1), dict(r=5), dict(depth=1), dict(depth=6),
    ):
        with pytest.raises(ValueError):
            RunRequest(input_keywords=["a"], output_keywords=["b"], **bad)


def test_request_defaults_and_use_judge():
    r = RunRequest(input_keywords=["a"], output_keywords=["b"])
    assert r.n0 == 2 and r.r == 3 and r.depth == 4 and r.use_judge is True


def test_obsidian_uri_encoding():
    u = obsidian_uri("Obsidian Vault_KANG", "10. Personal Growth/12 KB/노트 (A).md")
    assert u.startswith("obsidian://open?vault=Obsidian%20Vault_KANG&file=10.%20Personal%20Growth%2F12%20KB%2F")
    assert not u.endswith(".md") and " " not in u and "한" not in u


# ---------------------------------------------------------------- estimate
def fake_cfg(tmp_path, **overrides):
    base = dict(
        vault_path=tmp_path / "Obsidian Vault_KANG", cache_dir=tmp_path / "cache",
        walk_n0=2, walk_r=3, walk_depth=4, walk_max_leaves=300, sieve_retries=2,
        ollama_host="http://x", llm_model="m", sieve_temperature=0.0, llm_num_ctx=8192,
        llm_timeout=10, sieve_seed=0, keywords_context_chars=3000, keywords_min=3,
        keywords_max=8, keywords_max_links=3, compose_sentence_max_chars=140,
        compose_bridge_min_cos=0.35, compose_workers=1, compose_order_retries=2,
        report_dir=tmp_path / "reports", embed_model="e", use_centering=False,
    )
    base.update(overrides)
    return NS(**base)


def test_estimate_values_and_limit():
    req = RunRequest(input_keywords=["a"], output_keywords=["b"], n0=2, r=3, depth=4)
    cfg = NS(walk_max_leaves=300)
    est = estimate(req, cfg)
    assert est["n_leaves"] == 2 * 3 ** 4 == 162
    assert est["exceeds_limit"] is False
    assert est["estimated_llm_calls"] > 0 and est["estimated_seconds"] > 0


def test_estimate_exceeds_limit():
    req = RunRequest(input_keywords=["a"], output_keywords=["b"], n0=4, r=4, depth=5)
    cfg = NS(walk_max_leaves=300)
    est = estimate(req, cfg)
    assert est["n_leaves"] == 4 * 4 ** 5
    assert est["exceeds_limit"] is True


# ---------------------------------------------------------------- 파이프라인 단위 테스트 (가짜 의존성)
def make_walk_result():
    nodes = {
        0: NS(id=0, parent_id=None, level=0, note_path="A.md", title="A", domain="10",
              bridge_term=None, bridge_text=None, judge_score=None, embed_score=0.9, judge_failed=False,
              children_ids=[1]),
        1: NS(id=1, parent_id=0, level=1, note_path="B.md", title="B", domain="10",
              bridge_term="kw1", bridge_text="A에서 B로", judge_score=7.0, embed_score=0.6, judge_failed=False,
              children_ids=[]),
    }
    return NS(
        nodes=nodes, roots=[0], leaves=[1], dead_ends=[], warnings=["경고 테스트"],
        stats=NS(llm_calls=3, cache_hits=1, fallbacks=0),
        weights_by_round=[(0.7, 0.3, 0.0)],
    )


def make_composed(walk_result):
    class FakeGroup:
        def __init__(self, items):
            self.items = items
            self.ordering_fallback = False

    path = [walk_result.nodes[0], walk_result.nodes[1]]
    sent = NS(text="생성된 문장입니다.", fallback=False)
    bridge = NS(term="kw1", status="확인됨")
    leaf = NS(leaf_id=1, sentence=sent, path=path, bridges=[bridge], reflect=1, weak_bridges=0)
    return NS(
        leaves={1: leaf}, ordered_leaf_ids=[1], order=FakeGroup([1]),
        stats=NS(llm_calls=2, cache_hits=0, fallbacks=0),
    )


def fake_deps():
    walk_result = make_walk_result()
    composed = make_composed(walk_result)

    class FakeWalkParams:
        def __init__(self, n0, r, depth, judge_weight=0.6):
            self.n0, self.r, self.depth, self.judge_weight = n0, r, depth, judge_weight

        @classmethod
        def from_config(cls, cfg, n0=2, r=3, depth=4):
            return cls(n0, r, depth)

    class FakeReportParams:
        def __init__(self, input_keywords, output_keywords, walk_params):
            self.input_keywords, self.output_keywords, self.walk_params = input_keywords, output_keywords, walk_params

    return NS(
        run_walk=lambda *a, **k: walk_result,
        WalkParams=FakeWalkParams,
        WalkCancelled=WalkCancelled,
        compose_all=lambda *a, **k: composed,
        ComposeCancelled=Exception,
        render_report=lambda params, wr, comp: "# 리포트",
        save_report=lambda text, kws, d: __import__("pathlib").Path(d) / "r.md",
        ReportParams=FakeReportParams,
        KeywordStore=lambda *a, **k: NS(),
        OllamaChat=lambda *a, **k: NS(model_name="m", chat=lambda *a, **k: "{}"),
        JsonCache=lambda p: object(),
    )


def test_run_pipeline_schema(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "_deps", fake_deps)
    monkeypatch.setattr("dtwin.vault.load_vault", lambda cfg: NS(notes=[]))
    req = RunRequest(input_keywords=["PID", "안정성"], output_keywords=["새 아이디어"])
    out = run_pipeline(req, fake_cfg(tmp_path), NS(chunks=[]))
    r = out.result
    for key in ("input_keywords", "output_keywords", "params", "weights_by_round",
                "nodes", "sentences", "groups", "stats", "warnings"):
        assert key in r
    assert r["input_keywords"] == ["PID", "안정성"]
    assert len(r["nodes"]) == 2 and r["nodes"][0]["title"] == "A"
    assert len(r["sentences"]) == 1
    sent = r["sentences"][0]
    assert sent["text"] == "생성된 문장입니다." and sent["rank"] == 1
    assert sent["bridges"][0]["status"] == "확인됨"
    assert sent["path"][0]["title"] == "A" and sent["path"][0]["obsidian_uri"].startswith("obsidian://")
    assert r["stats"]["llm_calls"] == 5 and r["stats"]["cache_hits"] == 1
    assert r["warnings"] == ["경고 테스트"]


# ---------------------------------------------------------------- API
@pytest.fixture
def client(monkeypatch, tmp_path):
    web_app.JOBS.clear()
    ctx = NS(cfg=fake_cfg(tmp_path), searcher=NS(chunks=[]))
    monkeypatch.setattr(web_app, "get_ctx", lambda: ctx)
    return TestClient(web_app.app)


def wait_done(client, job_id, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error", "cancelled"):
            return j
        time.sleep(0.02)
    raise AssertionError("작업이 끝나지 않았습니다")


VALID_BODY = {"input_keywords": ["PID"], "output_keywords": ["아이디어"]}


def test_estimate_endpoint(client):
    r = client.post("/api/estimate", json=VALID_BODY)
    assert r.status_code == 200
    body = r.json()
    assert body["n_leaves"] == 2 * 3 ** 4
    assert body["exceeds_limit"] is False


def test_estimate_endpoint_exceeds_limit(client, monkeypatch, tmp_path):
    ctx = NS(cfg=fake_cfg(tmp_path, walk_max_leaves=5), searcher=NS(chunks=[]))
    monkeypatch.setattr(web_app, "get_ctx", lambda: ctx)
    r = client.post("/api/estimate", json=VALID_BODY)
    assert r.status_code == 422 and "너무 많습니다" in r.json()["detail"]


def test_job_lifecycle_and_save(client, monkeypatch):
    monkeypatch.setattr(web_app, "run_pipeline", lambda req, cfg, s, progress, cancel: (
        progress("문장 생성", 1, 2), PipelineOutput({"ok": 1}, {"raw": 1}))[1])
    monkeypatch.setattr(web_app, "save_job_report", lambda raw, cfg: "data/reports/x.md")
    r = client.post("/api/jobs", json=VALID_BODY)
    assert r.status_code == 200
    jid = r.json()["job_id"]
    j = wait_done(client, jid)
    assert j["status"] == "done" and j["result"] == {"ok": 1} and j["error"] is None
    assert client.post(f"/api/jobs/{jid}/save").json() == {"path": "data/reports/x.md"}


def test_job_cancel_sets_cancelled_status(client, monkeypatch):
    def slow_pipeline(req, cfg, s, progress, cancel):
        for _ in range(100):
            if cancel is not None and cancel.is_set():
                raise WalkCancelled()
            time.sleep(0.01)
        return PipelineOutput({}, {})

    monkeypatch.setattr(web_app, "run_pipeline", slow_pipeline)
    jid = client.post("/api/jobs", json=VALID_BODY).json()["job_id"]
    time.sleep(0.05)
    r = client.post(f"/api/jobs/{jid}/cancel")
    assert r.status_code == 200
    j = wait_done(client, jid)
    assert j["status"] == "cancelled"


def test_job_cancel_on_finished_job_409(client, monkeypatch):
    monkeypatch.setattr(web_app, "run_pipeline", lambda *a, **k: PipelineOutput({}, {}))
    jid = client.post("/api/jobs", json=VALID_BODY).json()["job_id"]
    wait_done(client, jid)
    assert client.post(f"/api/jobs/{jid}/cancel").status_code == 409


def test_job_errors_have_korean_messages(client, monkeypatch):
    def boom(*a, **k):
        raise LLMError("모델 'x'을(를) 찾을 수 없습니다.")
    monkeypatch.setattr(web_app, "run_pipeline", boom)
    j = wait_done(client, client.post("/api/jobs", json=VALID_BODY).json()["job_id"])
    assert j["status"] == "error" and "찾을 수 없습니다" in j["error"] and j["result"] is None

    monkeypatch.setattr(web_app, "run_pipeline", lambda *a, **k: 1 / 0)
    j = wait_done(client, client.post("/api/jobs", json=VALID_BODY).json()["job_id"])
    assert j["status"] == "error" and "예상치 못한 오류" in j["error"]


def test_validation_errors_are_422_korean(client):
    for body, text in [
        ({"input_keywords": [], "output_keywords": ["x"]}, "입력 키워드"),
        ({"input_keywords": ["x"], "output_keywords": []}, "아웃풋 키워드"),
        ({"input_keywords": ["x"], "output_keywords": ["y"], "n0": 0}, "시작 노트"),
        ({"input_keywords": ["x"], "output_keywords": ["y"], "r": 10}, "분기 수"),
    ]:
        r = client.post("/api/jobs", json=body)
        assert r.status_code == 422 and text in r.json()["detail"]


def test_unknown_job_404_and_save_before_done_409(client):
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.post("/api/jobs/nope/save").status_code == 404
    assert client.post("/api/jobs/nope/cancel").status_code == 404
    job = web_app.Job(id="pending")
    web_app.JOBS["pending"] = job
    assert client.post("/api/jobs/pending/save").status_code == 409


def test_status_without_index(monkeypatch, tmp_path):
    cfg = NS(vault_path=tmp_path / "V", ollama_host="http://127.0.0.1:9", embed_model="e", llm_model="l",
             use_centering=False, walk_n0=2, walk_r=3, walk_depth=4)
    monkeypatch.setattr(web_app, "load_config", lambda p: cfg)
    monkeypatch.setattr(web_app, "get_ctx", lambda: (_ for _ in ()).throw(SearchError("인덱스가 없습니다.")))
    web_app._ollama_cache.update(t=0.0, v=None)
    s = TestClient(web_app.app).get("/api/status").json()
    assert s["index_ready"] is False and "인덱스" in s["message"] and s["ollama_ok"] is False
    assert s["vault_name"] == "V"


def test_jobs_are_capped(client, monkeypatch):
    monkeypatch.setattr(web_app, "run_pipeline", lambda *a, **k: PipelineOutput({}, {}))
    for _ in range(web_app.MAX_JOBS + 5):
        client.post("/api/jobs", json=VALID_BODY)
    assert len(web_app.JOBS) <= web_app.MAX_JOBS


def test_index_page_has_required_elements(client):
    r = client.get("/")
    assert r.status_code == 200
    for needle in ('id="input-keywords"', 'id="output-keywords"', 'id="n0"', 'id="r"', 'id="depth"',
                   'id="run"', 'id="result"', 'id="cancel"'):
        assert needle in r.text
    assert "innerHTML" not in r.text            # XSS 방지: 모든 텍스트는 textContent로만
    assert "http://" not in r.text.replace("http://www.w3.org/2000/svg", "")   # 외부 리소스 없음
