from pathlib import Path

import numpy as np
import pytest

from dtwin.chunker import ChunkParams
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.index import build_index, load_index
from dtwin.search import SearchError, Searcher
from dtwin.vault import load_vault

P = ChunkParams(max_chars=300, min_chars=40, overlap=30)


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def built(tmp_path):
    v, idx = tmp_path / "vault", tmp_path / "idx"
    write(v, "10. G/11 A/pid.md", "# PID\n" + "비례 적분 미분 제어기. " * 15)
    write(v, "10. G/11 A/bode.md", "# Bode\n" + "주파수 응답 보드 선도. " * 15)
    write(v, "10. G/11 A/long.md", "\n".join(f"# 섹션{i}\n" + f"긴 노트 {i}번 내용. " * 20 for i in range(6)))
    notes = load_vault(Config(vault_path=v, exclude_folders=[])).notes
    emb = HashEmbedder()
    build_index(notes, emb, P, idx)
    return idx, emb


def test_exact_text_query_ranks_first(built):
    idx, emb = built
    s = Searcher(idx, emb)
    target = s.chunks[3]
    hits = s.search(target["embed_text"], k=3)
    assert hits[0].chunk["chunk_id"] == target["chunk_id"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_max_per_note_limit(built):
    idx, emb = built
    s = Searcher(idx, emb)
    long_chunks = [c for c in s.chunks if c["note_path"].endswith("long.md")]
    assert len(long_chunks) >= 4
    hits = s.search(long_chunks[0]["embed_text"], k=10, max_per_note=2)
    counts: dict[str, int] = {}
    for h in hits:
        counts[h.note_path] = counts.get(h.note_path, 0) + 1
    assert max(counts.values()) <= 2
    unlimited = s.search(long_chunks[0]["embed_text"], k=10, max_per_note=0)
    assert len(unlimited) > len(hits) or len(unlimited) == len(s.chunks)


def test_k_larger_than_index_and_min_score(built):
    idx, emb = built
    s = Searcher(idx, emb)
    assert len(s.search("아무 질문", k=1000, max_per_note=0)) == len(s.chunks)
    hits = s.search(s.chunks[0]["embed_text"], k=10, min_score=0.99)
    assert len(hits) == 1


def test_empty_query_returns_nothing(built):
    idx, emb = built
    assert Searcher(idx, emb).search("   ") == []


def test_model_mismatch_raises(built):
    idx, _ = built
    with pytest.raises(SearchError, match="모델"):
        Searcher(idx, HashEmbedder(model_name="other"))


def test_missing_index_raises(tmp_path):
    with pytest.raises(SearchError, match="index"):
        Searcher(tmp_path / "nope", HashEmbedder())


def test_dimension_mismatch_raises(built):
    idx, _ = built
    with pytest.raises(SearchError, match="차원"):
        Searcher(idx, HashEmbedder(dim=32)).search("질문")


def test_hit_properties(built):
    idx, emb = built
    h = Searcher(idx, emb).search("질문", k=1)[0]
    assert h.title and h.note_path.endswith(".md") and isinstance(h.text, str)


# ---------------------------------------------------------------- rank_notes
def test_rank_notes_sorted_and_note_unit(built):
    idx, emb = built
    s = Searcher(idx, emb)
    target = s.chunks[3]
    vec = s.embed_text(target["embed_text"])
    out = s.rank_notes(vec, k=3)
    assert len(out) == 3
    assert out[0].note_path == target["note_path"]
    assert out[0].score == pytest.approx(1.0, abs=1e-5)
    assert [h.score for h in out] == sorted((h.score for h in out), reverse=True)
    assert len({h.note_path for h in out}) == 3                 # 노트 단위 중복 없음
    assert out[0].top_folder == "10" and out[0].slot_folder == "11"


def test_rank_notes_excludes_given_paths(built):
    idx, emb = built
    s = Searcher(idx, emb)
    target = s.chunks[3]
    vec = s.embed_text(target["embed_text"])
    out = s.rank_notes(vec, k=10, exclude={target["note_path"]})
    assert all(h.note_path != target["note_path"] for h in out)
    assert len(out) == 2                                        # pid, bode만 남음 (long 제외는 안 함)


def test_rank_notes_excerpt_length_capped(built):
    idx, emb = built
    s = Searcher(idx, emb)
    long_chunks = [c for c in s.chunks if c["note_path"].endswith("long.md")]
    vec = s.embed_text(long_chunks[0]["embed_text"])
    out = s.rank_notes(vec, k=10, excerpt_chars=100)
    for h in out:
        assert 0 < len(h.excerpt) <= 100 + 60                   # 구분자/헤딩 여유


def test_rank_notes_tie_breaks_by_path(built):
    idx, emb = built
    s = Searcher(idx, emb)
    vec = np.zeros(s.vectors.shape[1])                           # 모든 노트 점수 동일(0)
    out = s.rank_notes(vec, k=10)
    paths = [h.note_path for h in out]
    assert paths == sorted(paths)


def test_rank_notes_empty_cases(built):
    idx, emb = built
    s = Searcher(idx, emb)
    vec = s.embed_text("아무 질문")
    assert s.rank_notes(vec, k=0) == []


def test_embed_text_unit_vector_and_cached(built):
    idx, emb = built
    s = Searcher(idx, emb)
    v1 = s.embed_text("같은 문자열")
    v2 = s.embed_text("같은 문자열")
    assert v1 is v2                                              # 캐시에서 같은 객체 반환
    assert np.linalg.norm(v1) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(v1, s.embed_query("같은 문자열"), atol=1e-6)
