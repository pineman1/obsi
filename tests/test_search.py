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
