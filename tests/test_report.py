from datetime import datetime

from dtwin.compose import BridgeCheck, ComposedSentence, ComposeResult, ComposeStats, LeafResult, OrderGroup
from dtwin.report import ReportParams, render_report, report_filename, save_report, slugify
from dtwin.walk import Node, WalkParams, WalkResult, WalkStats


def make_tree() -> WalkResult:
    """A(루트) -(kw1)-> B -(kw2)-> C 형태의 간단한 트리."""
    nodes = {
        0: Node(0, None, 0, "A.md", "A", "10"),
        1: Node(1, 0, 1, "B.md", "B", "10", bridge_term="kw1", bridge_text="A에서 B로", judge_score=8.0, embed_score=0.7),
        2: Node(2, 1, 2, "C.md", "C", "10", bridge_term="kw2", bridge_text="B에서 C로", judge_score=6.0, embed_score=0.5),
    }
    nodes[0].children_ids = [1]
    nodes[1].children_ids = [2]
    return WalkResult(
        params=WalkParams(n0=1, r=1, depth=2, max_leaves=10), weights_by_round=[(1, 0, 0), (0.5, 0.3, 0.2)],
        roots=[0], nodes=nodes, leaves=[2], stats=WalkStats(llm_calls=3, cache_hits=1, fallbacks=0),
        warnings=["테스트 경고"],
    )


def make_composed(tree: WalkResult, text="문장입니다.", fallback=False, weak=0) -> ComposeResult:
    path = tree.path_to(2)
    sent = ComposedSentence(leaf_id=2, text=text, used_notes=[1, 2], fallback=fallback)
    bridges = [BridgeCheck("kw1", "확인됨"), BridgeCheck("kw2", "약함" if weak else "확인됨")]
    leaf = LeafResult(leaf_id=2, sentence=sent, path=path, bridges=bridges, reflect=1, weak_bridges=weak)
    order = OrderGroup(items=[2])
    return ComposeResult(
        leaves={2: leaf}, order=order, ordered_leaf_ids=[2],
        stats=ComposeStats(llm_calls=2, cache_hits=1, fallbacks=0),
    )


def test_render_report_includes_keywords_settings_sentence_path_and_tree():
    tree = make_tree()
    composed = make_composed(tree)
    params = ReportParams(["입력1", "입력2"], ["아웃풋1"], tree.params)

    text = render_report(params, tree, composed)

    assert "입력1, 입력2" in text and "아웃풋1" in text
    assert "N0=1" in text and "r=1" in text and "depth=2" in text
    assert "문장입니다." in text
    assert "A —(kw1)→ B —(kw2)→ C" in text
    assert "A" in text and "B" in text and "C" in text        # 트리에도 포함
    assert "테스트 경고" in text
    assert "탐색 LLM 호출 3" in text and "문장·정렬 LLM 호출 2" in text


def test_render_report_marks_fallback_and_weak_bridge():
    tree = make_tree()
    composed = make_composed(tree, fallback=True, weak=1)
    params = ReportParams(["입력"], ["아웃풋"], tree.params)
    text = render_report(params, tree, composed)
    assert "폴백" in text and "약한 다리 1개" in text


def test_render_report_empty_leaves_still_renders():
    tree = make_tree()
    tree.leaves = []
    composed = ComposeResult(leaves={}, order=OrderGroup(items=[]), ordered_leaf_ids=[], stats=ComposeStats())
    params = ReportParams(["입력"], ["아웃풋"], tree.params)
    text = render_report(params, tree, composed)
    assert "## 정렬된 문장" in text and "## 트리" in text


# ---------------------------------------------------------------- 파일 저장
def test_slugify_keeps_korean_and_replaces_forbidden_chars():
    s = slugify('효율/발열*노이즈<>|비교')
    assert "/" not in s and "*" not in s and "<" not in s
    assert "효율" in s


def test_report_filename_format():
    now = datetime(2026, 12, 20, 9, 5)
    name = report_filename(["PID", "안정성"], now)
    assert name.startswith("20261220-0905_") and name.endswith(".md")
    assert "PID" in name


def test_save_report_writes_file_with_korean_slug(tmp_path):
    now = datetime(2026, 1, 2, 3, 4)
    path = save_report("내용입니다", ["한글 키워드"], tmp_path / "reports", now)
    assert path.exists() and path.read_text(encoding="utf-8") == "내용입니다"
    assert path.name.startswith("20260102-0304_") and "한글" in path.name
