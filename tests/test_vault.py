from pathlib import Path

import pytest

from dtwin.config import Config, ConfigError, load_config
from dtwin.vault import (
    extract_folder_number,
    extract_wikilinks,
    folder_numbers,
    load_vault,
)


def write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def make_cfg(root: Path, exclude=("22", "41", "42")) -> Config:
    return Config(vault_path=root, exclude_folders=list(exclude))


def by_path(res):
    return {n.path: n for n in res.notes}


# ---------------------------------------------------------------- 제외 규칙
def test_rag_false_excluded(tmp_path):
    write(tmp_path, "10 Growth/11 Major/a.md", "---\nrag: false\n---\n본문")
    write(tmp_path, "10 Growth/11 Major/b.md", "---\nrag: true\n---\n본문")
    res = load_vault(make_cfg(tmp_path))
    assert [n.title for n in res.notes] == ["b"]
    assert [(s.path, s.reason) for s in res.skipped] == [
        ("10 Growth/11 Major/a.md", "rag_false")
    ]


def test_rag_false_string_variants(tmp_path):
    write(tmp_path, "00 Core/01/a.md", '---\nrag: "false"\n---\n본문')
    write(tmp_path, "00 Core/01/b.md", "---\nrag: no\n---\n본문")
    res = load_vault(make_cfg(tmp_path))
    assert res.notes == []
    assert {s.reason for s in res.skipped} == {"rag_false"}


def test_excluded_folders_at_any_level(tmp_path):
    write(tmp_path, "20 Life/22 Health/a.md", "본문")          # 슬롯 단계
    write(tmp_path, "40 Close/41 Family/b.md", "본문")         # 슬롯 단계
    write(tmp_path, "42 Secret/c.md", "본문")                  # 최상위 단계
    write(tmp_path, "20 Life/21 Sleep/d.md", "본문")           # 정상
    res = load_vault(make_cfg(tmp_path))
    assert [n.path for n in res.notes] == ["20 Life/21 Sleep/d.md"]
    assert len(res.skipped) == 3
    assert {s.reason for s in res.skipped} == {"excluded_folder"}
    assert {s.detail for s in res.skipped} == {"22", "41", "42"}


def test_empty_body_excluded(tmp_path):
    write(tmp_path, "10 G/11 M/empty.md", "---\ndate: 2026-01-01\n---\n  \n\n")
    write(tmp_path, "10 G/11 M/blank.md", "")
    res = load_vault(make_cfg(tmp_path))
    assert res.notes == []
    assert {s.reason for s in res.skipped} == {"empty_body"}
    assert res.total_md == 2


def test_hidden_folders_and_non_md_ignored(tmp_path):
    write(tmp_path, ".obsidian/x.md", "본문")
    write(tmp_path, "10 G/11 M/note.md", "본문")
    write(tmp_path, "10 G/11 M/image.png", "x")
    write(tmp_path, "10 G/11 M/.hidden.md", "본문")
    res = load_vault(make_cfg(tmp_path))
    assert res.total_md == 1
    assert [n.title for n in res.notes] == ["note"]


# ---------------------------------------------------------------- frontmatter
def test_note_without_frontmatter(tmp_path):
    write(tmp_path, "10 G/11 M/plain.md", "그냥 본문입니다")
    n = load_vault(make_cfg(tmp_path)).notes[0]
    assert n.has_frontmatter is False
    assert n.rag is True
    assert n.status is None and n.date is None
    assert n.body == "그냥 본문입니다"


def test_broken_frontmatter_does_not_crash(tmp_path):
    write(tmp_path, "10 G/11 M/bad.md", "---\ndate: [unclosed\nstatus: : :\n---\n본문 내용")
    res = load_vault(make_cfg(tmp_path))
    n = res.notes[0]
    assert n.has_frontmatter is False
    assert "frontmatter_parse_error" in n.warnings
    assert n.body.strip() == "본문 내용"


def test_frontmatter_fields_and_bom(tmp_path):
    text = "\ufeff---\ndate: 2026-03-05\ncategory: 학습\nstatus: evergreen\ncomment: 핵심 한 줄\n---\n본문"
    write(tmp_path, "10 G/11 M/ok.md", text)
    n = load_vault(make_cfg(tmp_path)).notes[0]
    assert n.has_frontmatter is True
    assert n.date == "2026-03-05"
    assert n.category == "학습"
    assert n.status == "evergreen"
    assert n.comment == "핵심 한 줄"
    assert n.body == "본문"


def test_comment_from_body(tmp_path):
    write(tmp_path, "10 G/11 M/c.md", "내용\n- 코멘트: 본문에서 가져온 코멘트\n끝")
    n = load_vault(make_cfg(tmp_path)).notes[0]
    assert n.comment == "본문에서 가져온 코멘트"


def test_comment_none(tmp_path):
    write(tmp_path, "10 G/11 M/c.md", "코멘트 없음")
    assert load_vault(make_cfg(tmp_path)).notes[0].comment is None


# ---------------------------------------------------------------- 위키링크
def test_wikilink_forms_dedup_and_code_ignored():
    text = (
        "A [[노트1]] B [[노트2|별칭]] C [[노트3#헤딩]] D [[노트1]]\n"
        "`[[인라인코드]]`\n"
        "```\n[[코드블록]]\n```\n"
        "~~~\n[[틸드블록]]\n~~~\n"
        "E [[노트4#헤딩|별칭]] F ![[임베드노트]]"
    )
    assert extract_wikilinks(text) == ["노트1", "노트2", "노트3", "노트4", "임베드노트"]


# ---------------------------------------------------------------- 폴더 번호 / 한글
def test_extract_folder_number():
    assert extract_folder_number("11 Major") == "11"
    assert extract_folder_number("00 Core Self") == "00"
    assert extract_folder_number("22_건강") == "22"
    assert extract_folder_number("Inbox") is None
    assert extract_folder_number("2026 Archive") is None   # 세 자리 이상은 제외
    assert extract_folder_number("1 Single") is None


def test_folder_numbers_top_and_slot():
    assert folder_numbers(("10 Growth", "11 Major")) == ("10", "11")
    assert folder_numbers(("10 Growth",)) == ("10", None)
    assert folder_numbers(()) == (None, None)
    assert folder_numbers(("Misc", "11 X")) == (None, "11")


def test_korean_filename_and_folders(tmp_path):
    write(tmp_path, "50 커리어/51 기계공학/제어이론 정리.md", "PID 제어 [[Bode 선도]]")
    n = load_vault(make_cfg(tmp_path)).notes[0]
    assert n.title == "제어이론 정리"
    assert n.path == "50 커리어/51 기계공학/제어이론 정리.md"
    assert (n.top_folder, n.slot_folder, n.domain) == ("50", "51", "50")
    assert n.wikilinks == ["Bode 선도"]


def test_note_in_root_has_no_folder(tmp_path):
    write(tmp_path, "root.md", "본문")
    n = load_vault(make_cfg(tmp_path)).notes[0]
    assert n.top_folder is None and n.slot_folder is None


# ---------------------------------------------------------------- 해시
def test_content_hash_stable_and_changes(tmp_path):
    p = write(tmp_path, "10 G/11 M/h.md", "내용 A")
    h1 = load_vault(make_cfg(tmp_path)).notes[0].content_hash
    h2 = load_vault(make_cfg(tmp_path)).notes[0].content_hash
    assert h1 == h2
    p.write_text("내용 B", encoding="utf-8")
    h3 = load_vault(make_cfg(tmp_path)).notes[0].content_hash
    assert h3 != h1


def test_cp949_file_loads(tmp_path):
    p = tmp_path / "10 G" / "11 M" / "old.md"
    p.parent.mkdir(parents=True)
    p.write_bytes("한글 본문".encode("cp949"))
    n = load_vault(make_cfg(tmp_path)).notes[0]
    assert n.body == "한글 본문"
    assert "decoded_as_cp949" in n.warnings


# ---------------------------------------------------------------- config
def test_config_missing_vault(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f'vault_path: "{(tmp_path / "nope").as_posix()}"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(cfg)


def test_config_normalizes_exclude_folders(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f'vault_path: "{tmp_path.as_posix()}"\nexclude_folders: [22, "41", 5]\n', encoding="utf-8")
    c = load_config(cfg)
    assert c.exclude_folders == ["22", "41", "05"]
