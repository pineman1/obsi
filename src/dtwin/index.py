"""증분 인덱싱: data/index/ 에 vectors.npy + chunks.jsonl + manifest.json 을 저장한다.

- 노트의 content_hash가 같으면 기존 벡터를 재사용하고, 바뀐/새 노트만 임베딩한다.
- 임베딩 모델이나 청킹 파라미터가 바뀌면 전체를 다시 만든다.
- 저장은 임시 파일에 쓴 뒤 교체(os.replace)하며, manifest를 마지막에 써서 중간에 끊겨도 다음 실행이 감지한다.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .chunker import Chunk, ChunkParams, chunk_note
from .embedder import Embedder, ProgressFn
from .models import Note

INDEX_VERSION = 1
VECTORS_FILE = "vectors.npy"
CHUNKS_FILE = "chunks.jsonl"
MANIFEST_FILE = "manifest.json"


@dataclass
class IndexReport:
    total_notes: int = 0
    new: int = 0
    changed: int = 0
    unchanged: int = 0
    removed: int = 0
    total_chunks: int = 0
    embedded_chunks: int = 0
    dim: int = 0
    norm_min: float = 0.0
    norm_max: float = 0.0
    full_rebuild_reason: Optional[str] = None
    seconds: float = 0.0


# ---------------------------------------------------------------- 로드
def load_index(index_dir: Path) -> tuple[np.ndarray, list[dict], dict]:
    """(vectors[N,D], chunk 레코드 N개, manifest). 없거나 깨졌으면 FileNotFoundError/ValueError."""
    index_dir = Path(index_dir)
    manifest = json.loads((index_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    vectors = np.load(index_dir / VECTORS_FILE)
    chunks = [
        json.loads(line)
        for line in (index_dir / CHUNKS_FILE).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if manifest.get("version") != INDEX_VERSION:
        raise ValueError("인덱스 버전이 다릅니다.")
    if vectors.shape[0] != len(chunks):
        raise ValueError("vectors와 chunks 개수가 맞지 않습니다.")
    return vectors.astype(np.float32, copy=False), chunks, manifest


def _try_load(index_dir: Path):
    try:
        return load_index(index_dir), None
    except FileNotFoundError:
        return None, "기존 인덱스 없음"
    except Exception as e:  # 깨진 파일 -> 안전하게 전체 재생성
        return None, f"기존 인덱스 손상: {e}"


# ---------------------------------------------------------------- 저장
def _atomic_write(path: Path, writer) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        writer(f)
    os.replace(tmp, path)


def _save(index_dir: Path, vectors: np.ndarray, chunks: list[dict], manifest: dict) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(index_dir / VECTORS_FILE, lambda f: np.save(f, vectors))
    _atomic_write(
        index_dir / CHUNKS_FILE,
        lambda f: f.write(
            "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in chunks).encode("utf-8")
        ),
    )
    _atomic_write(
        index_dir / MANIFEST_FILE,
        lambda f: f.write(json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")),
    )


# ---------------------------------------------------------------- 빌드
def build_index(
    notes: list[Note],
    embedder: Embedder,
    params: ChunkParams,
    index_dir: Path,
    full: bool = False,
    progress: Optional[ProgressFn] = None,
) -> IndexReport:
    t0 = time.time()
    index_dir = Path(index_dir)
    report = IndexReport(total_notes=len(notes))
    current = {n.path: n for n in notes}

    old, load_msg = (None, "--full 지정") if full else _try_load(index_dir)
    old_vectors = old_chunks = None
    old_hashes: dict[str, str] = {}
    if old is not None:
        old_vectors, old_chunks, old_manifest = old
        if old_manifest.get("embed_model") != embedder.model_name:
            old, load_msg = None, (
                f"임베딩 모델 변경 ({old_manifest.get('embed_model')} -> {embedder.model_name})"
            )
        elif old_manifest.get("chunk_params") != params.as_dict():
            old, load_msg = None, "청킹 파라미터 변경"
        else:
            old_hashes = old_manifest.get("notes", {})
    if old is None:
        old_vectors, old_chunks, old_hashes = None, None, {}
        report.full_rebuild_reason = load_msg

    new_paths = [p for p in current if p not in old_hashes]
    changed_paths = [p for p in current if p in old_hashes and old_hashes[p] != current[p].content_hash]
    unchanged = {p for p in current if p in old_hashes and old_hashes[p] == current[p].content_hash}
    removed = [p for p in old_hashes if p not in current]
    report.new, report.changed = len(new_paths), len(changed_paths)
    report.unchanged, report.removed = len(unchanged), len(removed)

    # 재사용할 기존 행
    kept_vecs: list[np.ndarray] = []
    kept_chunks: list[dict] = []
    if old_chunks is not None and unchanged:
        keep_idx = [i for i, c in enumerate(old_chunks) if c["note_path"] in unchanged]
        kept_chunks = [old_chunks[i] for i in keep_idx]
        if keep_idx:
            kept_vecs = [old_vectors[keep_idx]]

    # 새로 임베딩할 청크
    fresh: list[Chunk] = []
    for p in new_paths + changed_paths:
        fresh.extend(chunk_note(current[p], params))
    fresh_vecs = embedder.embed([c.embed_text for c in fresh], progress) if fresh else None
    report.embedded_chunks = len(fresh)

    if fresh_vecs is not None and kept_vecs and fresh_vecs.shape[1] != kept_vecs[0].shape[1]:
        raise ValueError("기존 벡터와 새 벡터의 차원이 다릅니다. --full 로 다시 만드세요.")

    all_vecs = kept_vecs + ([fresh_vecs] if fresh_vecs is not None else [])
    vectors = np.concatenate(all_vecs, axis=0) if all_vecs else np.zeros((0, 0), dtype=np.float32)
    chunk_dicts = kept_chunks + [
        {**c.model_dump(), "chunk_id": c.chunk_id} for c in fresh
    ]

    # (note_path, chunk_idx) 순으로 정렬 -> 결과가 항상 같은 순서
    order = sorted(range(len(chunk_dicts)), key=lambda i: (chunk_dicts[i]["note_path"], chunk_dicts[i]["chunk_idx"]))
    chunk_dicts = [chunk_dicts[i] for i in order]
    if len(order):
        vectors = vectors[order]

    manifest = {
        "version": INDEX_VERSION,
        "embed_model": embedder.model_name,
        "dim": int(vectors.shape[1]) if vectors.size else 0,
        "chunk_params": params.as_dict(),
        "notes": {p: n.content_hash for p, n in current.items()},
    }
    _save(index_dir, vectors, chunk_dicts, manifest)

    report.total_chunks = len(chunk_dicts)
    report.dim = manifest["dim"]
    if vectors.size:
        norms = np.linalg.norm(vectors, axis=1)
        report.norm_min, report.norm_max = float(norms.min()), float(norms.max())
    report.seconds = time.time() - t0
    return report
