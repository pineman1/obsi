"""CLI 진입점.  사용:  python -m dtwin.cli stats [--show-skipped]"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn

from .cache import JsonCache
from .chunker import ChunkParams
from .compose import compose_all
from .config import ConfigError, load_config
from .embedder import EmbedError, HashEmbedder, OllamaEmbedder
from .geometry import center_vectors, hubness_report, nearest_neighbor_cosine, pair_cosine_stats
from .index import build_index, load_index
from .keywords import KeywordStore
from .llm import LLMError, OllamaChat
from .report import ReportParams, render_report, save_report
from .search import SearchError, Searcher
from .vault import load_vault
from .walk import WalkCancelled, WalkParams, run_walk

app = typer.Typer(add_completion=False, help="Digital Twin CLI")
console = Console()


@app.callback()
def _main() -> None:
    """Digital Twin CLI"""


class _CountingChat:
    """OllamaChat을 감싸 호출 횟수를 센다 (keywords CLI 통계용)."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.model_name = inner.model_name
        self.n_calls = 0

    def chat(self, messages: list[dict], json_mode: bool = False) -> str:
        self.n_calls += 1
        return self._inner.chat(messages, json_mode=json_mode)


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


@app.command()
def keywords(
    limit: int = typer.Option(0, "--limit", help="처리할 노트 수 제한 (0이면 전체)"),
    show: str = typer.Option(None, "--show", help="제목 일부가 일치하는 노트의 키워드를 표로 출력"),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    """모든 노트의 키워드를 미리 뽑아 캐시한다 (중단 후 재실행하면 이어서 진행)."""
    try:
        cfg = load_config(config)
    except ConfigError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    notes = load_vault(cfg).notes
    if limit > 0:
        notes = notes[:limit]

    base_llm = OllamaChat(
        cfg.ollama_host, cfg.llm_model, temperature=cfg.sieve_temperature,
        num_ctx=cfg.llm_num_ctx, timeout=cfg.llm_timeout, seed=cfg.sieve_seed,
    )
    llm = _CountingChat(base_llm)
    cache = JsonCache(cfg.cache_dir / "keywords_cache.jsonl")
    store = KeywordStore(
        llm, cache, context_chars=cfg.keywords_context_chars, min_n=cfg.keywords_min,
        max_n=cfg.keywords_max, max_links=cfg.keywords_max_links,
    )

    try:
        with Progress(
            TextColumn("키워드 추출"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeRemainingColumn(), console=console, transient=True,
        ) as prog:
            task = prog.add_task("keywords", total=len(notes))
            store.ensure(notes, progress=lambda d, t: prog.update(task, total=t, completed=d))
    except LLMError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    n_fallback = sum(1 for p in store._by_path if any(k.source == "fallback" for k in store.get(p)))
    n_ok = len(store) - n_fallback
    total_kw = sum(len(store.get(n.path)) for n in notes)
    rows = [
        ("노트 수", str(len(notes))),
        ("  └ 성공", str(n_ok)),
        ("  └ 폴백", str(n_fallback)),
        ("평균 키워드 수", f"{(total_kw / len(notes)):.1f}" if notes else "0.0"),
        ("LLM 호출 수", str(llm.n_calls)),
    ]
    console.print(_kv_table("키워드 추출 결과", rows))

    if show:
        target = next((n for n in notes if show in n.title), None)
        if target is None:
            console.print(f"[yellow]'{show}'이(가) 포함된 노트를 찾을 수 없습니다.[/yellow]")
            return
        kws = store.get_or_extract(target)
        t = Table(title=f"키워드: {target.title}", title_justify="left")
        t.add_column("term")
        t.add_column("gloss", overflow="fold")
        t.add_column("kind")
        t.add_column("idf", justify="right")
        t.add_column("source")
        for k in kws:
            t.add_row(k.term, k.gloss, k.kind, f"{k.idf:.2f}", k.source)
        console.print(t)


def _parse_keyword_list(raw: str) -> list[str]:
    return [k.strip() for k in raw.split(",") if k.strip()]


def _print_walk_tree(console: Console, result) -> None:
    def recurse(node_id: int, prefix: str) -> None:
        node = result.nodes[node_id]
        if node.parent_id is None:
            console.print(f"{node.title}", highlight=False, markup=False)
        else:
            judge = f"{node.judge_score:.1f}" if node.judge_score is not None else "-"
            fail = " (judge 실패)" if node.judge_failed else ""
            console.print(
                f"{prefix}└─({node.bridge_term})→ {node.title} "
                f"[판단 {judge}/임베딩 {node.embed_score:.2f}]{fail}",
                highlight=False, markup=False,
            )
        for cid in node.children_ids:
            recurse(cid, prefix + "   ")

    for root_id in result.roots:
        recurse(root_id, "")


@app.command()
def walk(
    input_kw: str = typer.Option(..., "--in", help="입력 키워드 (쉼표로 구분, 1~5개)"),
    output_kw: str = typer.Option(..., "--out", help="아웃풋 키워드 (쉼표로 구분, 1~5개)"),
    n0: int = typer.Option(0, "--n0", help="시작 노트 수 (0이면 config의 walk_n0)"),
    r: int = typer.Option(0, "--r", help="분기 수 (0이면 config의 walk_r)"),
    depth: int = typer.Option(0, "--depth", help="깊이 (0이면 config의 walk_depth)"),
    tree_only: bool = typer.Option(False, "--tree-only", help="문장 생성 없이 트리만 출력"),
    no_order: bool = typer.Option(False, "--no-order", help="문장은 만들되 계층 정렬은 생략(원래 순서 사용)"),
    save: bool = typer.Option(False, "--save", help="리포트를 마크다운으로 config의 report_dir에 저장"),
    config: Path = typer.Option(Path("config.yaml"), "--config", "-c"),
) -> None:
    """키워드 연상 분기 탐색: 입력 키워드에서 출발해 노트 키워드를 다리 삼아 아웃풋 키워드로 가지를 뻗고, 문장을 만들어 정렬한다."""
    import time

    try:
        cfg = load_config(config)
        input_keywords = _parse_keyword_list(input_kw)
        output_keywords = _parse_keyword_list(output_kw)
        if not (1 <= len(input_keywords) <= 5) or not (1 <= len(output_keywords) <= 5):
            raise ValueError("입력/아웃풋 키워드는 1~5개여야 합니다.")
        overrides = {}
        if n0:
            overrides["n0"] = n0
        if r:
            overrides["r"] = r
        if depth:
            overrides["depth"] = depth
        params = WalkParams.from_config(cfg, **overrides)
        searcher = _make_searcher(cfg)
        notes = load_vault(cfg).notes
        notes_by_path = {n.path: n for n in notes}
        llm = OllamaChat(
            cfg.ollama_host, cfg.llm_model, temperature=cfg.sieve_temperature,
            num_ctx=cfg.llm_num_ctx, timeout=cfg.llm_timeout, seed=cfg.sieve_seed,
        )
        kw_cache = JsonCache(cfg.cache_dir / "keywords_cache.jsonl")
        keyword_store = KeywordStore(
            llm, kw_cache, context_chars=cfg.keywords_context_chars, min_n=cfg.keywords_min,
            max_n=cfg.keywords_max, max_links=cfg.keywords_max_links,
        )
        walk_cache = JsonCache(cfg.cache_dir / "walk_cache.jsonl")
        t0 = time.time()
        with Progress(
            TextColumn("탐색"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeRemainingColumn(), console=console, transient=True,
        ) as prog:
            task = prog.add_task("walk", total=None)
            result = run_walk(
                input_keywords, output_keywords, searcher, keyword_store, notes_by_path, llm, walk_cache,
                params, max_retries=cfg.sieve_retries,
                progress=lambda stage, d, t: prog.update(task, total=t, completed=d, description=stage),
            )

        composed = None
        if not tree_only:
            sent_cache = JsonCache(cfg.cache_dir / "compose_cache.jsonl")
            order_cache = JsonCache(cfg.cache_dir / "order_cache.jsonl")
            with Progress(
                TextColumn("문장 생성"), BarColumn(), TextColumn("{task.completed}/{task.total}"),
                TimeRemainingColumn(), console=console, transient=True,
            ) as prog:
                task = prog.add_task("compose", total=len(result.leaves))
                composed = compose_all(
                    result, searcher, notes_by_path, llm, sent_cache, order_cache,
                    input_keywords, output_keywords, max_chars=cfg.compose_sentence_max_chars,
                    bridge_min_cos=cfg.compose_bridge_min_cos, max_retries=cfg.sieve_retries,
                    order_retries=cfg.compose_order_retries, workers=cfg.compose_workers,
                    progress=lambda stage, d, t: prog.update(task, total=t, completed=d, description=stage),
                )
            if no_order:
                composed.ordered_leaf_ids = list(result.leaves)
    except (ConfigError, SearchError, EmbedError, LLMError, ValueError) as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)
    except WalkCancelled:
        console.print("[yellow]취소되었습니다(탐색 단계).[/yellow]")
        raise typer.Exit(code=1)

    console.print(f"[bold]입력[/bold] {', '.join(input_keywords)}  [bold]아웃풋[/bold] {', '.join(output_keywords)}")
    console.print(f"설정: n0={params.n0}, r={params.r}, depth={params.depth}\n")

    if composed is None:
        _print_walk_tree(console, result)
    else:
        for rank, leaf_id in enumerate(composed.ordered_leaf_ids, 1):
            leaf = composed.leaves[leaf_id]
            badges = []
            if leaf.sentence.fallback:
                badges.append("폴백")
            if leaf.weak_bridges:
                badges.append(f"약한 다리 {leaf.weak_bridges}개")
            badge_str = f" [yellow]({', '.join(badges)})[/yellow]" if badges else ""
            console.print(f"{rank}. {leaf.sentence.text}{badge_str}")
            path_line = " ".join(
                [leaf.path[0].title] + [f"—({n.bridge_term})→ {n.title}" for n in leaf.path[1:]]
            )
            console.print(f"   [dim]경로: {path_line}[/dim]", highlight=False, markup=False)
        console.print()
        _print_walk_tree(console, result)

    console.print(
        f"\n잎 개수 {len(result.leaves)} | dead-end {len(result.dead_ends)} | "
        f"탐색 LLM 호출 {result.stats.llm_calls} | 캐시 적중 {result.stats.cache_hits} | "
        f"폴백 {result.stats.fallbacks}"
        + (
            f" | 문장/정렬 LLM 호출 {composed.stats.llm_calls} | 캐시 적중 {composed.stats.cache_hits} | "
            f"폴백 {composed.stats.fallbacks}"
            if composed is not None else ""
        )
        + f" | 소요 {time.time() - t0:.1f}초"
    )
    for w in result.warnings:
        console.print(f"[yellow]⚠ {w}[/yellow]")

    if save:
        if composed is None:
            console.print("[yellow]--tree-only 에서는 리포트를 저장할 수 없습니다.[/yellow]")
        else:
            report_params = ReportParams(input_keywords, output_keywords, params)
            text = render_report(report_params, result, composed)
            path = save_report(text, input_keywords, cfg.report_dir)
            console.print(f"\n[green]리포트 저장됨: {path}[/green]")


def _make_searcher(cfg, center: bool | None = None) -> Searcher:
    embedder = OllamaEmbedder(cfg.ollama_host, cfg.embed_model, batch_size=cfg.embed_batch_size)
    return Searcher(cfg.index_dir, embedder, center=cfg.use_centering if center is None else center)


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


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):  # Windows 콘솔 한글 깨짐 방지
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass
    app()
