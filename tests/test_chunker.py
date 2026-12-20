from dtwin.chunker import (
    ChunkParams,
    build_embed_text,
    chunk_note,
    merge_small,
    split_long,
    split_sections,
)
from dtwin.models import Note


def make_note(body: str, path="10. G/12 KB/테스트.md", comment=None) -> Note:
    return Note(path=path, title="테스트", body=body, content_hash="h",
                top_folder="10", slot_folder="12", comment=comment)


P = ChunkParams(max_chars=300, min_chars=40, overlap=30)


def test_split_sections_heading_path():
    body = "서문 내용\n# A\na 본문\n## A1\na1 본문\n# B\nb 본문"
    secs = split_sections(body)
    assert secs == [
        ([], "서문 내용"),
        (["A"], "a 본문"),
        (["A", "A1"], "a1 본문"),
        (["B"], "b 본문"),
    ]


def test_heading_inside_code_fence_ignored():
    body = "# 제목\n```python\n# 주석이지 헤딩 아님\nx = 1\n```\n끝"
    secs = split_sections(body)
    assert len(secs) == 1
    assert "# 주석이지 헤딩 아님" in secs[0][1]


def test_merge_small_forward_and_tail():
    secs = [(["A"], "짧음"), (["B"], "x" * 60), (["C"], "꼬리")]
    out = merge_small(secs, min_chars=40)
    assert len(out) == 1                       # 꼬리는 앞 섹션에 붙는다
    assert out[0][0] == ["A"]
    assert "짧음" in out[0][1] and "꼬리" in out[0][1]


def test_split_long_respects_max_chars_paragraphs():
    text = "\n\n".join(["문단 " + str(i) + " " + "가" * 100 for i in range(10)])
    pieces = split_long(text, P)
    assert len(pieces) > 1
    assert all(len(p) <= P.max_chars for p in pieces)
    assert "".join(pieces).count("문단") == 10     # 내용 유실 없음


def test_hard_split_single_huge_paragraph_with_overlap():
    text = "한 문장입니다. " * 200                      # 개행 없는 거대 문단
    pieces = split_long(text, P)
    assert len(pieces) > 3
    assert all(len(p) <= P.max_chars for p in pieces)
    # 인접 조각은 겹친다
    assert pieces[0][-10:] in pieces[1]


def test_chunk_note_indices_and_embed_text():
    body = "# 개요\n" + "내용 " * 30 + "\n# 상세\n" + "자세한 내용 " * 30
    chunks = chunk_note(make_note(body, comment="핵심 코멘트"), ChunkParams(300, 40, 30))
    assert [c.chunk_idx for c in chunks] == list(range(len(chunks)))
    assert chunks[0].heading_path == ["개요"]
    assert chunks[0].embed_text.startswith("테스트 > 개요")
    assert "코멘트: 핵심 코멘트" in chunks[0].embed_text
    assert chunks[0].chunk_id == "10. G/12 KB/테스트.md#0"
    assert (chunks[0].top_folder, chunks[0].slot_folder) == ("10", "12")


def test_note_with_only_headings_still_chunked():
    chunks = chunk_note(make_note("# 제목만\n## 소제목만"), P)
    assert len(chunks) == 1 and "제목만" in chunks[0].text


def test_short_note_single_chunk():
    chunks = chunk_note(make_note("짧은 메모입니다."), P)
    assert len(chunks) == 1 and chunks[0].text == "짧은 메모입니다."


def test_build_embed_text_without_heading():
    assert build_embed_text("제목", [], "본문") == "제목\n본문"


def test_invalid_params():
    import pytest
    with pytest.raises(ValueError):
        ChunkParams(max_chars=100, overlap=100)


# ---------------------------------------------------------------- clean_text
from dtwin.chunker import clean_text  # noqa: E402


def test_clean_removes_image_embeds_and_keeps_text():
    t = "앞 ![[Pasted image 20261212.png]] 뒤\n![그림](a.png)\n끝"
    out = clean_text(t)
    assert "Pasted" not in out and "a.png" not in out
    assert "앞" in out and "뒤" in out and "끝" in out


def test_clean_wikilinks_to_plain_text():
    assert clean_text("[[MLP]] 한계") == "MLP 한계"
    assert clean_text("[[노트|별칭]] 보기") == "별칭 보기"
    assert clean_text("[[노트#헤딩]] 참고") == "노트 참고"
    assert clean_text("[[#헤딩만]]") == "헤딩만"


def test_clean_footnote_markers_but_not_links_or_code():
    t = "장점이 있다[1]. 또 있다 [2][6].\n링크 [1](http://x.com)\n`a[1]` 와\n```\nb[0] = c[2]\n```"
    out = clean_text(t)
    assert "[1]." not in out and "[2]" not in out.split("\n")[0] and "[6]" not in out
    assert "[1](http://x.com)" in out          # 마크다운 링크 유지
    assert "`a[1]`" in out and "b[0] = c[2]" in out   # 코드 안은 유지


def test_chunk_note_uses_cleaned_text_and_headings():
    body = "# [[MLP]] 한계\n근거가 되는 내용입니다 ![[img.png]] 계속됩니다[3]. " * 3
    chunks = chunk_note(make_note(body), ChunkParams(300, 10, 30))
    assert chunks[0].heading_path == ["MLP 한계"]
    assert "![[" not in chunks[0].text and "[3]" not in chunks[0].text


def test_clean_version_in_params():
    assert ChunkParams().as_dict()["clean_version"] == 1
