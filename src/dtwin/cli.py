"""CLI 진입점.  사용:  python -m dtwin.cli stats [--show-skipped]"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn

from .chunker import ChunkParams
from .config import ConfigError, load_config
from .contribution import compute_contribution
from .embedder import EmbedError, HashEmbedder, OllamaEmbedder
from .geometry import center_vectors, hubness_report, nearest_neighbor_cosine, pair_cosine_stats
from .index import build_index, load_index
from .insight import build_sources, generate_insight
from .llm import LLMError, OllamaChat
from .navigation import STOP_REASONS_KO, NavParams, NavResult, build_note_space, run_navigation
from .rag import answer_question
from .report import render_report, save_report
from .search import SearchError, Searcher
from .sieve import JsonCache, run_sieve
from .vault import load_vault
from .voyage import V1Params, run_voyage

app = typer.Typer(add_completion=False, help="Digital Twin CLI")
console = Console()


@app.callback()
def _main() -> None:
    """Digital Twin CLI"""


def _kv_table(title: str, rows: list[tuple[str, str]]) -> Table:
    t = Table(title=title, show_header=False, title_justify="left")
    t.add_column("항목", style="cyan")
    t.add_column("값", justify="right")
    for k, v in rows:
        t.add_row(k, v)
    return t


@app.command()
def stats(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="설정 파일 경로"),
    show_skipped: bool = typer.Option(False, "--show-skipped", help="제외된 노트 목록 출력"),
) -> None:
    """볼트를 읽고 통계를 출력한다."""
    try:
        cfg = load_config(config)
    except ConfigError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    res = load_vault(cfg)
    notes = res.notes
    reasons = Counter(s.reason for s in res.skipped)

    console.print(
        _kv_table(
            "요약",
            [
                ("볼트", str(cfg.vault_path)),
                ("전체 .md 수", str(res.total_md)),
                ("로드된 노트 수", str(len(notes))),
                ("제외된 노트 수", str(len(res.skipped))),
                ("  └ rag: false", str(reasons.get("rag_false", 0))),
                (f"  └ 제외 폴더 ({', '.join(cfg.exclude_folders)})", str(reasons.get("excluded_folder", 0))),
                ("  └ 빈 본문", str(reasons.get("empty_body", 0))),
                ("  └ 읽기 오류", str(reasons.get("read_error", 0))),
                ("frontmatter 없음/깨짐", str(sum(1 for n in notes if not n.has_frontmatter))),
                ("위키링크 총 개수", str(sum(len(n.wikilinks) for n in notes))),
            ],
        )
    )

    top = Counter(n.top_folder or "(번호 없음)" for n in notes)
    t = Table(title="최상위 폴더별 노트 수", title_justify="left")
    t.add_column("폴더")
    t.add_column("노트 수", justify="right")
    for k in sorted(top):
        t.add_row(k, str(top[k]))
    console.print(t)

    slot = Counter((n.top_folder or "--", n.slot_folder or "--") for n in notes)
    t = Table(title="슬롯(하위) 폴더별 노트 수", title_justify="left")
    t.add_column("최상위")
    t.add_column("슬롯")
    t.add_column("노트 수", justify="right")
    for (a, b) in sorted(slot):
        t.add_row(a, b, str(slot[(a, b)]))
    console.print(t)

    st = Counter(n.status or "(없음)" for n in notes)
    t = Table(title="status별 노트 수", title_justify="left")
    t.add_column("status")
    t.add_column("노트 수", justify="right")
    for k in sorted(st):
        t.add_row(k, str(st[k]))
    console.print(t)

    if show_skipped:
        t = Table(title="제외된 노트", title_justify="left")
        t.add_column("이유")
        t.add_column("경로", overflow="fold")
        for s in res.skipped:
            reason = s.reason + (f" ({s.detail})" if s.detail else "")
            t.add_row(reason, s.path)
        console.print(t)


@app.command()
def index(
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c", help="설정 파일 경로"),
    full: bool = typer.Option(False, "--full", help="기존 인덱스를 무시하고 전체 재생성"),
    fake: bool = typer.Option(False, "--fake", help="Ollama 없이 가짜 임베더로 드라이런 (의미 없는 벡터)"),
) -> None:
    """볼트를 청킹 -> 임베딩해서 data/index 에 저장한다 (바뀐 노트만 증분 처리)."""
    try:
        cfg = load_config(config)
        params = ChunkParams(cfg.chunk_max_chars, cfg.chunk_min_chars, cfg.chunk_overlap)
    except (ConfigError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    notes = load_vault(cfg).notes
    embedder = (
        HashEmbedder()
        if fake
        else OllamaEmbedder(cfg.ollama_host, cfg.embed_model, batch_size=cfg.embed_batch_size)
    )
    if fake:
        console.print("[yellow]--fake: 가짜 임베더 사용 (진짜 인덱스를 만들려면 옵션 없이 실행)[/yellow]")

    try:
        with Progress(
            TextColumn("임베딩"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeRemainingColumn(), console=console, transient=True,
        ) as prog:
            task = prog.add_task("embed", total=None)
            report = build_index(
                notes, embedder, params, cfg.index_dir, full=full,
                progress=lambda done, total: prog.update(task, total=total, completed=done),
            )
    except EmbedError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    rows = [
        ("노트 수", str(report.total_notes)),
        ("  └ 새 노트", str(report.new)),
        ("  └ 변경된 노트", str(report.changed)),
        ("  └ 변경 없음(재사용)", str(report.unchanged)),
        ("  └ 삭제된 노트", str(report.removed)),
        ("전체 청크 수", str(report.total_chunks)),
        ("이번에 임베딩한 청크", str(report.embedded_chunks)),
        ("벡터 차원", str(report.dim)),
        ("벡터 길이 min / max", f"{report.norm_min:.6f} / {report.norm_max:.6f}"),
        ("소요 시간", f"{report.seconds:.1f}초"),
    ]
    if report.full_rebuild_reason:
        rows.insert(0, ("전체 재생성 사유", report.full_rebuild_reason))
    console.print(_kv_table("인덱싱 결과", rows))


def _make_searcher(cfg, center: bool | None = None) -> Searcher:
    embedder = OllamaEmbedder(cfg.ollama_host, cfg.embed_model, batch_size=cfg.embed_batch_size)
    return Searcher(cfg.index_dir, embedder, center=cfg.use_centering if center is None else center)


def _append_contribution_and_key(
    console: Console,
    cfg,
    searcher: Searcher,
    result: NavResult,
    question: str,
    goal: "str | None",
    mode: str,
    no_key: bool,
    strict: bool | None,
    save: bool,
) -> None:
    """8단계: navigate/voyage 명령 출력 뒤에 나침반 기여도 + 핵심 키를 이어서 출력(+ --save 저장)."""
    space = build_note_space(searcher)
    contrib = compute_contribution(space, result)

    console.print("\n[bold]나침반 기여도[/bold]")
    if not contrib.rows:
        console.print("[yellow]경로가 비어 있어 기여도를 계산할 수 없습니다.[/yellow]")
    else:
        t = Table(title_justify="left")
        for col, just in [("노트", "left"), ("유형", "left"), ("이득(°)", "right"),
                          ("기여도(%)", "right"), ("정렬도", "right")]:
            t.add_column(col, justify=just, overflow="fold")
        for r in contrib.rows:
            gain_cell = f"{r.gain_deg:+.1f}" + (f" ({r.label})" if r.label else "")
            t.add_row(r.title, r.phase, gain_cell, f"{r.pct:.1f}", f"{r.alignment:+.2f}")
        console.print(t)
        if contrib.no_positive_gain:
            console.print("[yellow]⚠ 목표에 가까워진 스텝이 없습니다.[/yellow]")

    insight = None
    if no_key:
        console.print("\n[bold]핵심 키[/bold]\n(--no-key: 생성하지 않음)")
    elif not result.steps:
        console.print("\n[bold]핵심 키[/bold]\n경로가 비어 있어 생성할 수 없습니다.")
    else:
        llm = OllamaChat(
            cfg.ollama_host, cfg.llm_model, temperature=cfg.sieve_temperature,
            num_ctx=cfg.llm_num_ctx, timeout=cfg.llm_timeout, seed=cfg.sieve_seed,
        )
        cache = JsonCache(cfg.cache_dir / "insight_cache.jsonl")
        note_paths = [s.note_path for s in result.steps]
        q_vec = result.q_vec if result.q_vec is not None else searcher.embed_query(question)
        sources = build_sources(note_paths, searcher, q_vec, context_chars=cfg.key_context_chars)
        insight = generate_insight(
            question, sources, llm, cache, goal=goal, max_retries=cfg.sieve_retries,
            max_checked=cfg.key_max_checked, max_regens=cfg.key_max_regens,
            strict=cfg.key_strict if strict is None else strict,
        )
        console.print("\n[bold]핵심 키[/bold]")
        if insight.refused:
            console.print(f"[yellow]{insight.text}[/yellow]")
        else:
            console.print(insight.text, highlight=False, markup=False)
            s = insight.summary
            console.print(
                f"[dim]검증: 전체 {s.n_sentences}문장 중 지지 {s.supported} / 부분지지 {s.partial} / "
                f"불일치 {s.unsupported} / 미검증 {s.unchecked} / 인용누락 {s.uncited}"
                + (f" / 제거됨 {s.removed}" if s.removed else "") + "[/dim]"
            )
            if insight.sources:
                st = Table(title="출처", title_justify="left")
                st.add_column("번호", justify="right")
                st.add_column("제목")
                st.add_column("경로", overflow="fold")
                for src in insight.sources:
                    st.add_row(str(src.index), src.title, src.note_path)
                console.print(st)

    if save:
        text = render_report(
            question, result, contrib, insight, mode=mode, goal=goal,
        )
        path = save_report(text, question, cfg.report_dir)
        console.print(f"\n[green]리포트 저장됨: {path}[/green]")


@app.command()
def search(
    query: str = typer.Argument(..., help="검색할 질문/문장"),
    k: int = typer.Option(0, "--k", "-k", help="결과 개수 (0이면 config의 search_top_k)"),
    center: bool = typer.Option(None, "--center/--no-center", help="평균 벡터 제거 검색 (생략하면 config의 use_centering)"),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    """질문과 가까운 청크 top-k를 점수와 함께 보여준다 (LLM 없음)."""
    try:
        cfg = load_config(config)
        hits = _make_searcher(cfg, center).search(
            query, k=k or cfg.search_top_k,
            max_per_note=cfg.search_max_per_note, min_score=cfg.search_min_score,
        )
    except (ConfigError, SearchError, EmbedError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    if not hits:
        console.print("[yellow]검색 결과가 없습니다.[/yellow]")
        return
    t = Table(title=f"검색 결과: {query}", title_justify="left")
    t.add_column("#", justify="right")
    t.add_column("점수", justify="right")
    t.add_column("노트")
    t.add_column("섹션")
    t.add_column("미리보기", overflow="fold")
    for i, h in enumerate(hits, 1):
        t.add_row(str(i), f"{h.score:.3f}", h.title, h.heading or "-", h.text.replace("\n", " ")[:80])
    console.print(t)


@app.command("geometry-report")
def geometry_report(
    k: int = typer.Option(10, "--k", help="hubness 계산에 쓰는 이웃 수"),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    """임베딩 공간의 각도 분포와 hubness를 원본/centering 후로 비교한다."""
    try:
        cfg = load_config(config)
        vectors, chunks, _ = load_index(cfg.index_dir)
    except (ConfigError, FileNotFoundError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)
    if len(chunks) < k + 2:
        console.print("[yellow]청크가 너무 적어 통계를 낼 수 없습니다.[/yellow]")
        return

    import numpy as np
    paths = sorted({c["note_path"] for c in chunks})
    pid = {p: i for i, p in enumerate(paths)}
    groups = np.array([pid[c["note_path"]] for c in chunks])

    def stats(V):
        pc = pair_cosine_stats(V, groups)
        hub = hubness_report(V, groups, k)
        return [
            f"{pc['mean']:.3f}", f"{pc['std']:.3f}", f"{pc['mean_angle_deg']:.1f}°",
            f"{nearest_neighbor_cosine(V, groups):.3f}",
            f"{hub['skew']:.2f}", str(hub["max_k_occurrence"]), f"{hub['anti_hub_frac']*100:.0f}%",
        ]

    raw, cen = stats(vectors), stats(center_vectors(vectors))
    labels = [
        "다른 노트 쌍의 평균 코사인", "  └ 표준편차", "  └ 평균 각도",
        "최근접(다른 노트) 평균 코사인", f"hubness 왜도 (k={k})",
        "최대 k-occurrence", "anti-hub 비율",
    ]
    t = Table(title=f"임베딩 공간 진단 (청크 {len(chunks)}개 / 노트 {len(paths)}개)", title_justify="left")
    t.add_column("지표")
    t.add_column("원본", justify="right")
    t.add_column("centering 후", justify="right")
    for lab, a, b in zip(labels, raw, cen):
        t.add_row(lab, a, b)
    console.print(t)
    console.print("해석: 평균 각도가 90°에 가깝고 표준편차가 클수록 방향 구분이 쉽고, hubness 왜도는 0에 가까울수록 좋습니다.")


@app.command()
def sieve(
    question: str = typer.Argument(..., help="질문"),
    n: int = typer.Option(0, "--n", help="1차 필터로 남길 노트 수 (0이면 config의 sieve_candidates)"),
    top: int = typer.Option(15, "--top", help="결과 표에 보여줄 상위 노트 수 (0이면 전부)"),
    reasons: bool = typer.Option(False, "--reasons", help="노트별 채점 근거 한 줄도 출력"),
    no_cache: bool = typer.Option(False, "--no-cache", help="캐시를 읽지도 쓰지도 않음"),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    """2단계 깔때기: 핵심 지표로 후보 N개를 고른 뒤, LLM이 세부 지표로 채점한다."""
    import time

    try:
        cfg = load_config(config)
        searcher = _make_searcher(cfg)
        llm = OllamaChat(
            cfg.ollama_host, cfg.llm_model, temperature=cfg.sieve_temperature,
            num_ctx=cfg.llm_num_ctx, timeout=cfg.llm_timeout, seed=cfg.sieve_seed,
        )
        cache = JsonCache(None if no_cache else cfg.cache_dir / "sieve_cache.jsonl")
        t0 = time.time()
        with Progress(
            TextColumn("채점"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeRemainingColumn(), console=console, transient=True,
        ) as prog:
            task = prog.add_task("score", total=None)
            res = run_sieve(
                question, searcher, llm, cache,
                n=n or cfg.sieve_candidates, context_chars=cfg.sieve_context_chars,
                max_retries=cfg.sieve_retries,
                progress=lambda d, t: prog.update(task, total=t, completed=d),
            )
    except (ConfigError, SearchError, EmbedError, LLMError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    crit = Table(title="평가 지표", title_justify="left")
    crit.add_column("구분")
    crit.add_column("지표")
    crit.add_column("설명", overflow="fold")
    for m in res.criteria.metrics:
        is_core = m is res.criteria.core
        crit.add_row("★ 핵심" if is_core else "세부", m.name, m.description)
    console.print(crit)
    if res.criteria.from_fallback:
        console.print("[yellow]LLM이 지표를 만들지 못해 기본 지표를 사용했습니다.[/yellow]")

    shown = res.scored if top == 0 else res.scored[:top]
    t = Table(
        title=f"채점 결과 (노트 {res.n_notes_total}개 중 1차 후보 {len(res.candidates)}개, 상위 {len(shown)}개 표시)",
        title_justify="left",
    )
    t.add_column("#", justify="right")
    t.add_column("종합", justify="right")
    for m in res.criteria.metrics:
        t.add_column(m.name, justify="right")
    t.add_column("노트", overflow="fold")
    t.add_column("폴더")
    t.add_column("1차", justify="right")
    for i, sc in enumerate(shown, 1):
        comp = "실패" if sc.failed else f"{sc.composite:.1f}"
        cells = ["-" if sc.scores.get(m.name) is None else f"{sc.scores[m.name]:.0f}" for m in res.criteria.metrics]
        c = sc.candidate
        folder = "/".join(x for x in (c.top_folder, c.slot_folder) if x) or "-"
        t.add_row(str(i), comp, *cells, c.title, folder, f"{c.stage1_score:.3f}")
    console.print(t)

    if reasons:
        r = Table(title="채점 근거", title_justify="left")
        r.add_column("노트")
        r.add_column("근거", overflow="fold")
        for sc in shown:
            r.add_row(sc.candidate.title, sc.reason or "-")
        console.print(r)

    console.print(
        f"후보 {len(res.scored)}개: 정상 {len(res.scored) - res.n_failed - res.n_incomplete}, "
        f"일부 지표 누락 {res.n_incomplete}, 실패 {res.n_failed} | "
        f"캐시 적중 {res.cache_hits} | 소요 {time.time() - t0:.1f}초"
    )


@app.command("navigate")
def navigate_cmd(
    question: str = typer.Argument(..., help="출발점이 되는 질문"),
    goal: str = typer.Option(..., "--goal", "-g", help="원하는 답의 조건/방향성 (목적지)"),
    steps: int = typer.Option(0, "--steps", help="최대 스텝 (0이면 config의 nav_max_steps)"),
    no_sieve: bool = typer.Option(False, "--no-sieve", help="LLM 채점 없이 임베딩만으로 빠르게 항해"),
    no_cache: bool = typer.Option(False, "--no-cache", help="채점 캐시를 쓰지 않음"),
    alternatives: bool = typer.Option(False, "--alternatives", help="각 스텝에서 아깝게 탈락한 후보도 출력"),
    no_key: bool = typer.Option(False, "--no-key", help="나침반 기여도 뒤의 핵심 키를 생성하지 않음"),
    strict: bool = typer.Option(None, "--strict/--no-strict", help="근거 불일치 문장을 제거 (생략하면 config의 key_strict)"),
    save: bool = typer.Option(False, "--save", help="리포트를 마크다운으로 config의 report_dir에 저장"),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    """Version 2 항해: 질문(출발)에서 목표 조건(목적지)까지 노트를 징검다리로 이동한다."""
    import time

    try:
        cfg = load_config(config)
        params = NavParams.from_config(cfg, steps or None)
        searcher = _make_searcher(cfg)
        llm = None
        if not no_sieve:
            llm = OllamaChat(
                cfg.ollama_host, cfg.llm_model, temperature=cfg.sieve_temperature,
                num_ctx=cfg.llm_num_ctx, timeout=cfg.llm_timeout, seed=cfg.sieve_seed,
            )
        cache = JsonCache(None if no_cache else cfg.cache_dir / "sieve_cache.jsonl")
        t0 = time.time()
        with Progress(
            TextColumn("2차 채점"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeRemainingColumn(), console=console, transient=True,
        ) as prog:
            task = prog.add_task("score", total=None)
            res, sieve_res = run_navigation(
                question, goal, searcher, params, llm=llm, cache=cache,
                n_pool=cfg.sieve_candidates, context_chars=cfg.sieve_context_chars,
                max_retries=cfg.sieve_retries,
                progress=lambda d, t: prog.update(task, total=t, completed=d),
            )
    except (ConfigError, SearchError, EmbedError, LLMError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    console.print(f"[bold]질문[/bold] {question}\n[bold]목표[/bold] {goal}")
    console.print(
        f"후보 풀 {res.pool_size}개 | 홈 도메인 {res.home_domain or '-'} | "
        f"질문→목표 각도 {res.start_angle_deg:.1f}° | 채점 {'사용' if sieve_res else '미사용(--no-sieve)'}"
    )
    if not res.steps:
        console.print(f"[yellow]이동하지 않았습니다: {STOP_REASONS_KO.get(res.stop_reason, res.stop_reason)}[/yellow]")
    else:
        route = " → ".join(["질문"] + [f"[{s.phase}] {s.title}" for s in res.steps] + ["목표"])
        console.print("\n항해 경로\n" + route, markup=False, highlight=False)

        t = Table(title="스텝별 점수", title_justify="left")
        for col, just in [("#", "right"), ("유형", "left"), ("노트", "left"), ("도메인", "left"),
                          ("나침반", "right"), ("진전", "right"), ("채점", "right"), ("탐험", "right"),
                          ("합계", "right"), ("목표까지 각도", "right")]:
            t.add_column(col, justify=just, overflow="fold")
        for s in res.steps:
            t.add_row(
                str(s.step), s.phase, s.title, s.domain, f"{s.dir_cos:+.2f}", f"{s.progress:+.2f}",
                f"{s.sieve:.2f}", f"{s.lam * s.explore:.2f}", f"{s.total:.2f}",
                f"{s.angle_before_deg:.1f}° → {s.angle_after_deg:.1f}°",
            )
        console.print(t)
        if alternatives:
            a = Table(title="탈락한 차선책", title_justify="left")
            a.add_column("#", justify="right")
            a.add_column("후보 (합계)", overflow="fold")
            for s in res.steps:
                a.add_row(str(s.step), ", ".join(f"{n} ({v:.2f})" for n, v in s.alternatives) or "-")
            console.print(a)
        console.print(
            f"중단 사유: {STOP_REASONS_KO.get(res.stop_reason, res.stop_reason)} | "
            f"목표까지 {res.start_angle_deg:.1f}° → {res.final_angle_deg:.1f}° | 소요 {time.time() - t0:.1f}초"
        )

    _append_contribution_and_key(console, cfg, searcher, res, question, goal, "V2", no_key, strict, save)


@app.command("voyage")
def voyage_cmd(
    question: str = typer.Argument(..., help="출발점이 되는 질문 (목적지 없음)"),
    steps: int = typer.Option(0, "--steps", help="최대 스텝 (0이면 config의 nav_max_steps)"),
    no_sieve: bool = typer.Option(False, "--no-sieve", help="LLM 채점 없이 임베딩만으로 빠르게 항해"),
    no_cache: bool = typer.Option(False, "--no-cache", help="채점 캐시를 쓰지 않음"),
    alternatives: bool = typer.Option(False, "--alternatives", help="각 스텝에서 아깝게 탈락한 후보도 출력"),
    explore_ratio: float = typer.Option(0.0, "--explore-ratio", help="탐험 스텝 비율 (0이면 config의 nav1_explore_ratio)"),
    no_key: bool = typer.Option(False, "--no-key", help="나침반 기여도 뒤의 핵심 키를 생성하지 않음"),
    strict: bool = typer.Option(None, "--strict/--no-strict", help="근거 불일치 문장을 제거 (생략하면 config의 key_strict)"),
    save: bool = typer.Option(False, "--save", help="리포트를 마크다운으로 config의 report_dir에 저장"),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    """Version 1 항해 (대항해 시대): 질문(출발)만 가지고 미지의 노트를 엮어 잠정 목적지까지 항해한다."""
    import time

    try:
        cfg = load_config(config)
        nav_params = NavParams.from_config(cfg, steps or None)
        v1params = V1Params.from_config(cfg)
        if explore_ratio > 0:
            v1params = V1Params(
                explore_ratio=explore_ratio, w_rel=v1params.w_rel, w_div=v1params.w_div,
                w_dom=v1params.w_dom, w_sieve=v1params.w_sieve, max_angle_deg=v1params.max_angle_deg,
                goal_mix=v1params.goal_mix,
            )
        searcher = _make_searcher(cfg)
        llm = None
        if not no_sieve:
            llm = OllamaChat(
                cfg.ollama_host, cfg.llm_model, temperature=cfg.sieve_temperature,
                num_ctx=cfg.llm_num_ctx, timeout=cfg.llm_timeout, seed=cfg.sieve_seed,
            )
        cache = JsonCache(None if no_cache else cfg.cache_dir / "sieve_cache.jsonl")
        t0 = time.time()
        with Progress(
            TextColumn("2차 채점"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeRemainingColumn(), console=console, transient=True,
        ) as prog:
            task = prog.add_task("score", total=None)
            res, sieve_res = run_voyage(
                question, searcher, v1params, nav_params, llm=llm, cache=cache,
                n_pool=cfg.sieve_candidates, context_chars=cfg.sieve_context_chars,
                max_retries=cfg.sieve_retries,
                progress=lambda d, t: prog.update(task, total=t, completed=d),
            )
    except (ConfigError, SearchError, EmbedError, LLMError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    console.print(f"[bold]질문[/bold] {question}")
    console.print(
        f"후보 풀 {res.pool_size}개 | 홈 도메인 {res.home_domain or '-'} | "
        f"채점 {'사용' if sieve_res else '미사용(--no-sieve)'}"
    )
    if not res.steps:
        console.print(f"[yellow]이동하지 않았습니다: {STOP_REASONS_KO.get(res.stop_reason, res.stop_reason)}[/yellow]")
        _append_contribution_and_key(console, cfg, searcher, res, question, None, "V1", no_key, strict, save)
        return

    route = " → ".join(["질문"] + [f"[{s.phase}] {s.title}" for s in res.steps] + ["g*"])
    console.print("\n항해 경로\n" + route, markup=False, highlight=False)

    t = Table(title="스텝별 점수", title_justify="left")
    for col, just in [("#", "right"), ("유형", "left"), ("노트", "left"), ("도메인", "left"),
                      ("rel/나침반", "right"), ("div/진전", "right"), ("탐험보너스", "right"),
                      ("채점", "right"), ("합계", "right")]:
        t.add_column(col, justify=just, overflow="fold")
    for s in res.steps:
        if s.phase == "탐험":
            t.add_row(
                str(s.step), s.phase, s.title, s.domain, f"{s.rel:+.2f}" if s.rel is not None else "-",
                f"{s.div:+.2f}" if s.div is not None else "-", f"{s.lam * s.explore:.2f}",
                f"{s.sieve:.2f}", f"{s.total:.2f}",
            )
        else:
            t.add_row(
                str(s.step), s.phase, s.title, s.domain, f"{s.dir_cos:+.2f}", f"{s.progress:+.2f}",
                "-", f"{s.sieve:.2f}", f"{s.total:.2f}",
            )
    console.print(t)
    if alternatives:
        a = Table(title="탈락한 차선책", title_justify="left")
        a.add_column("#", justify="right")
        a.add_column("후보 (합계)", overflow="fold")
        for s in res.steps:
            a.add_row(str(s.step), ", ".join(f"{n} ({v:.2f})" for n, v in s.alternatives) or "-")
        console.print(a)

    if res.synthesized_goal:
        sg = res.synthesized_goal
        console.print(
            f"\n합성 목표 g*: 질문과의 각도 {sg['angle_q_g_deg']:.1f}°"
        )
        if sg["nearest_notes"]:
            near = ", ".join(f"{n} ({c:.2f})" for n, c in sg["nearest_notes"])
            console.print(f"g*에 가까운 노트: {near}")

    console.print(
        f"\n중단 사유: {STOP_REASONS_KO.get(res.stop_reason, res.stop_reason)} | "
        f"소요 {time.time() - t0:.1f}초"
    )

    _append_contribution_and_key(console, cfg, searcher, res, question, None, "V1", no_key, strict, save)


@app.command()
def ask(
    question: str = typer.Argument(..., help="내 노트에 물어볼 질문"),
    k: int = typer.Option(0, "--k", "-k", help="사용할 청크 개수 (0이면 config의 search_top_k)"),
    show_context: bool = typer.Option(False, "--show-context", help="LLM에 넣은 자료 전문 출력"),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    """베이스라인 RAG: 검색 -> 인용 강제 프롬프트 -> 답변 + 인용 검증."""
    try:
        cfg = load_config(config)
        searcher = _make_searcher(cfg)
        llm = OllamaChat(
            cfg.ollama_host, cfg.llm_model, temperature=cfg.llm_temperature,
            num_ctx=cfg.llm_num_ctx, timeout=cfg.llm_timeout,
        )
        with console.status("검색 및 생성 중..."):
            res = answer_question(
                question, searcher, llm, k=k or cfg.search_top_k,
                max_per_note=cfg.search_max_per_note, min_score=cfg.search_min_score,
            )
    except (ConfigError, SearchError, EmbedError, LLMError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    console.print()
    console.print(res.answer, highlight=False, markup=False)
    if res.sources:
        t = Table(title="근거 자료", title_justify="left")
        t.add_column("번호", justify="right")
        t.add_column("점수", justify="right")
        t.add_column("노트")
        t.add_column("섹션")
        for i, h in enumerate(res.sources, 1):
            t.add_row(f"[{i}]", f"{h.score:.3f}", h.title, h.heading or "-")
        console.print(t)
    if res.ungrounded:
        console.print(f"[yellow]⚠ 인용이 없거나 잘못된 문장 {len(res.ungrounded)}개 (외부 지식이 섞였을 수 있음)[/yellow]")
    if show_context:
        from .rag import build_context
        console.print("\n[bold]--- LLM에 전달한 자료 ---[/bold]")
        console.print(build_context(res.sources), highlight=False, markup=False)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # Windows 콘솔 한글 깨짐 방지
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    app()
