import json
from pathlib import Path

import numpy as np

from dtwin.chunker import ChunkParams
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.index import build_index, load_index
from dtwin.vault import load_vault

P = ChunkParams(max_chars=300, min_chars=40, overlap=30)


class CountingEmbedder(HashEmbedder):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.texts: list[str] = []

    def embed(self, texts, progress=None):
        self.texts.extend(texts)
        return super().embed(texts, progress)


def write(root: Path, rel: str, text: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def notes_of(root: Path):
    return load_vault(Config(vault_path=root, exclude_folders=[])).notes


def make_vault(tmp_path: Path) -> Path:
    v = tmp_path / "vault"
    write(v, "10. G/11 A/a.md", "# A\n" + "알파 내용 " * 20)
    write(v, "10. G/12 B/b.md", "# B\n" + "베타 내용 " * 20)
    write(v, "00. C/01 D/c.md", "감마 짧은 메모를 충분히 길게 써서 최소 길이를 넘깁니다 " * 2)
    return v


def test_initial_build(tmp_path):
    v, idx = make_vault(tmp_path), tmp_path / "idx"
    r = build_index(notes_of(v), HashEmbedder(), P, idx)
    assert r.new == 3 and r.changed == r.unchanged == r.removed == 0
    vectors, chunks, manifest = load_index(idx)
    assert vectors.shape == (r.total_chunks, 64) == (len(chunks), manifest["dim"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6)
    assert 0.999 < r.norm_min <= r.norm_max < 1.001
    assert set(manifest["notes"]) == {n["note_path"] for n in chunks}
    assert chunks == sorted(chunks, key=lambda c: (c["note_path"], c["chunk_idx"]))
    assert chunks[0]["chunk_id"] == f'{chunks[0]["note_path"]}#0'


def test_rerun_without_changes_embeds_nothing(tmp_path):
    v, idx = make_vault(tmp_path), tmp_path / "idx"
    build_index(notes_of(v), HashEmbedder(), P, idx)
    emb = CountingEmbedder()
    r = build_index(notes_of(v), emb, P, idx)
    assert r.unchanged == 3 and r.new == r.changed == 0
    assert emb.texts == [] and r.embedded_chunks == 0 and r.full_rebuild_reason is None


def test_only_changed_note_is_reembedded(tmp_path):
    v, idx = make_vault(tmp_path), tmp_path / "idx"
    build_index(notes_of(v), HashEmbedder(), P, idx)
    v1, c1, _ = load_index(idx)
    write(v, "10. G/11 A/a.md", "# A\n" + "완전히 다른 내용 " * 20)
    emb = CountingEmbedder()
    r = build_index(notes_of(v), emb, P, idx)
    assert (r.changed, r.unchanged, r.new) == (1, 2, 0)
    assert emb.texts and all("완전히 다른" in t for t in emb.texts)
    v2, c2, _ = load_index(idx)
    # 안 바뀐 노트의 벡터는 그대로
    for path in ("10. G/12 B/b.md", "00. C/01 D/c.md"):
        i1 = [i for i, c in enumerate(c1) if c["note_path"] == path]
        i2 = [i for i, c in enumerate(c2) if c["note_path"] == path]
        assert np.array_equal(v1[i1], v2[i2])


def test_new_and_removed_notes(tmp_path):
    v, idx = make_vault(tmp_path), tmp_path / "idx"
    build_index(notes_of(v), HashEmbedder(), P, idx)
    (v / "10. G/12 B/b.md").unlink()
    write(v, "10. G/12 B/new.md", "# N\n" + "새 노트 내용 " * 20)
    r = build_index(notes_of(v), HashEmbedder(), P, idx)
    assert (r.new, r.removed, r.unchanged) == (1, 1, 2)
    _, chunks, manifest = load_index(idx)
    paths = {c["note_path"] for c in chunks}
    assert "10. G/12 B/b.md" not in paths and "10. G/12 B/new.md" in paths
    assert "10. G/12 B/b.md" not in manifest["notes"]


def test_model_change_triggers_full_rebuild(tmp_path):
    v, idx = make_vault(tmp_path), tmp_path / "idx"
    build_index(notes_of(v), HashEmbedder(), P, idx)
    emb = CountingEmbedder(model_name="another-model")
    r = build_index(notes_of(v), emb, P, idx)
    assert "임베딩 모델 변경" in r.full_rebuild_reason
    assert r.embedded_chunks == r.total_chunks > 0


def test_chunk_params_change_triggers_full_rebuild(tmp_path):
    v, idx = make_vault(tmp_path), tmp_path / "idx"
    build_index(notes_of(v), HashEmbedder(), P, idx)
    r = build_index(notes_of(v), HashEmbedder(), ChunkParams(200, 40, 30), idx)
    assert r.full_rebuild_reason == "청킹 파라미터 변경"


def test_full_flag(tmp_path):
    v, idx = make_vault(tmp_path), tmp_path / "idx"
    build_index(notes_of(v), HashEmbedder(), P, idx)
    r = build_index(notes_of(v), HashEmbedder(), P, idx, full=True)
    assert r.embedded_chunks == r.total_chunks and r.unchanged == 0 and r.new == 3


def test_corrupt_index_rebuilds(tmp_path):
    v, idx = make_vault(tmp_path), tmp_path / "idx"
    build_index(notes_of(v), HashEmbedder(), P, idx)
    (idx / "chunks.jsonl").write_text("", encoding="utf-8")     # 개수 불일치
    r = build_index(notes_of(v), HashEmbedder(), P, idx)
    assert "손상" in r.full_rebuild_reason and r.embedded_chunks == r.total_chunks


def test_empty_vault(tmp_path):
    idx = tmp_path / "idx"
    r = build_index([], HashEmbedder(), P, idx)
    assert r.total_chunks == 0
    vectors, chunks, manifest = load_index(idx)
    assert vectors.shape[0] == 0 and chunks == [] and manifest["notes"] == {}
    json.dumps(manifest)
