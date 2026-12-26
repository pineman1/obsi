"""FastAPI 서버. 작업은 단일 워커 스레드에서 순차 실행한다(Ollama 동시 호출 방지)."""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from ..config import ConfigError, load_config
from ..embedder import EmbedError, OllamaEmbedder
from ..llm import LLMError
from ..search import SearchError, Searcher
from ..walk import WalkCancelled
from .pipeline import PipelineOutput, RunRequest, estimate, run_pipeline, save_job_report

log = logging.getLogger("dtwin.web")
STATIC = Path(__file__).parent / "static"
MAX_JOBS = 50

app = FastAPI(title="Digital Twin 항해")


# ---------------------------------------------------------------- 컨텍스트 (설정 + Searcher)
@dataclass
class Context:
    cfg: Any
    searcher: Searcher
    key: tuple


_ctx: Optional[Context] = None
_ctx_lock = threading.Lock()


def config_path() -> Path:
    return Path(os.environ.get("DTWIN_CONFIG", "config.yaml"))


def get_ctx() -> Context:
    """설정은 매 요청마다 다시 읽고, 인덱스가 바뀌었을 때만 Searcher를 다시 만든다."""
    global _ctx
    with _ctx_lock:
        cfg = load_config(config_path())
        manifest = Path(cfg.index_dir) / "manifest.json"
        mtime = manifest.stat().st_mtime if manifest.exists() else None
        key = (mtime, cfg.use_centering, cfg.embed_model, cfg.ollama_host, str(cfg.index_dir))
        if _ctx is not None and _ctx.key == key:
            _ctx.cfg = cfg
            return _ctx
        embedder = OllamaEmbedder(cfg.ollama_host, cfg.embed_model, batch_size=cfg.embed_batch_size)
        searcher = Searcher(cfg.index_dir, embedder, center=cfg.use_centering)
        _ctx = Context(cfg, searcher, key)
        return _ctx


# ---------------------------------------------------------------- 작업
@dataclass
class Job:
    id: str
    status: str = "queued"          # queued | running | done | error | cancelled
    stage: str = "대기 중"
    done: int = 0
    total: int = 0
    result: Optional[dict] = None
    error: Optional[str] = None
    raw: Optional[dict] = None
    created: float = field(default_factory=time.time)
    cancel_event: threading.Event = field(default_factory=threading.Event)


JOBS: "OrderedDict[str, Job]" = OrderedDict()
JOBS_LOCK = threading.Lock()
EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dtwin-job")


def _run_job(job: Job, req: RunRequest) -> None:
    job.status = "running"
    job.stage = "준비 중"

    def progress(stage: str, done: int = 0, total: int = 0) -> None:
        job.stage, job.done, job.total = stage, done, total

    try:
        ctx = get_ctx()
        out: PipelineOutput = run_pipeline(req, ctx.cfg, ctx.searcher, progress, job.cancel_event)
        job.result, job.raw, job.status = out.result, out.raw, "done"
    except WalkCancelled:
        job.status, job.stage = "cancelled", "취소됨"
    except Exception as e:
        from ..compose import ComposeCancelled
        if isinstance(e, ComposeCancelled):
            job.status, job.stage = "cancelled", "취소됨"
        elif isinstance(e, (ConfigError, SearchError, EmbedError, LLMError, ValueError)):
            job.error, job.status = str(e), "error"
        else:                                                # noqa: BLE001
            log.exception("작업 실패")
            job.error, job.status = f"예상치 못한 오류: {type(e).__name__}: {e}", "error"


def _get_job(job_id: str) -> Job:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "작업을 찾을 수 없습니다.")
    return job


@app.exception_handler(RequestValidationError)
async def _validation_handler(request, exc: RequestValidationError):
    msgs = []
    for err in exc.errors():
        msg = str(err.get("msg", "")).removeprefix("Value error, ")
        msgs.append(msg or "입력값이 올바르지 않습니다.")
    return JSONResponse(status_code=422, content={"detail": "; ".join(dict.fromkeys(msgs))})


# ---------------------------------------------------------------- API
_ollama_cache: dict = {"t": 0.0, "v": None}


def check_ollama(cfg) -> tuple[bool, str]:
    now = time.time()
    if _ollama_cache["v"] is not None and now - _ollama_cache["t"] < 10:
        return _ollama_cache["v"]
    try:
        r = httpx.get(f"{cfg.ollama_host.rstrip('/')}/api/tags", timeout=1.5)
        names = [m.get("name", "") for m in r.json().get("models", [])]
        have = lambda m: any(n == m or n.startswith(m + ":") for n in names)      # noqa: E731
        missing = [m for m in (cfg.embed_model, cfg.llm_model) if not have(m)]
        v = (not missing, "" if not missing else "없는 모델: " + ", ".join(f"ollama pull {m}" for m in missing))
    except Exception:                                                              # noqa: BLE001
        v = (False, "Ollama 서버에 연결할 수 없습니다. Ollama 앱을 실행하세요.")
    _ollama_cache.update(t=now, v=v)
    return v


@app.get("/api/status")
def api_status():
    out: dict = {"index_ready": False, "message": ""}
    try:
        cfg = load_config(config_path())
    except ConfigError as e:
        return {**out, "message": str(e), "ollama_ok": False}
    ok, msg = check_ollama(cfg)
    out.update(
        ollama_ok=ok, ollama_message=msg, embed_model=cfg.embed_model, llm_model=cfg.llm_model,
        use_centering=cfg.use_centering, vault_name=Path(cfg.vault_path).name,
        defaults={"n0": cfg.walk_n0, "r": cfg.walk_r, "depth": cfg.walk_depth},
    )
    try:
        ctx = get_ctx()
        chunks = ctx.searcher.chunks
        out.update(index_ready=True, n_chunks=len(chunks), n_notes=len({c["note_path"] for c in chunks}))
    except (SearchError, ConfigError) as e:
        out["message"] = str(e)
    return out


@app.post("/api/estimate")
def api_estimate(req: RunRequest):
    try:
        cfg = get_ctx().cfg
    except (ConfigError, SearchError) as e:
        raise HTTPException(409, str(e))
    est = estimate(req, cfg)
    if est["exceeds_limit"]:
        raise HTTPException(
            422, f"예상 문장 수가 너무 많습니다(최대 {est['max_leaves']}개)."
        )
    return est


@app.post("/api/jobs")
def api_create_job(req: RunRequest):
    try:
        cfg = get_ctx().cfg
    except (ConfigError, SearchError) as e:
        raise HTTPException(409, str(e))
    est = estimate(req, cfg)
    if est["exceeds_limit"]:
        raise HTTPException(422, f"예상 문장 수가 너무 많습니다(최대 {est['max_leaves']}개).")
    job = Job(id=uuid.uuid4().hex[:12])
    with JOBS_LOCK:
        JOBS[job.id] = job
        while len(JOBS) > MAX_JOBS:
            JOBS.popitem(last=False)
    EXECUTOR.submit(_run_job, job, req)
    return {"job_id": job.id}


@app.get("/api/jobs/{job_id}")
def api_get_job(job_id: str):
    job = _get_job(job_id)
    return {
        "status": job.status,
        "progress": {"stage": job.stage, "done": job.done, "total": job.total},
        "result": job.result if job.status == "done" else None,
        "error": job.error,
    }


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str):
    job = _get_job(job_id)
    if job.status in ("done", "error", "cancelled"):
        raise HTTPException(409, "이미 끝난 작업은 취소할 수 없습니다.")
    job.cancel_event.set()
    return {"status": "cancelling"}


@app.post("/api/jobs/{job_id}/save")
def api_save_job(job_id: str):
    job = _get_job(job_id)
    if job.status != "done" or not job.raw:
        raise HTTPException(409, "완료된 작업만 저장할 수 있습니다.")
    try:
        return {"path": save_job_report(job.raw, get_ctx().cfg)}
    except Exception as e:                                                         # noqa: BLE001
        raise HTTPException(500, f"리포트를 저장하지 못했습니다: {e}")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})
