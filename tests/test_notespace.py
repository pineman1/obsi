from pathlib import Path

import numpy as np
import pytest

from dtwin.chunker import ChunkParams
from dtwin.config import Config
from dtwin.embedder import HashEmbedder
from dtwin.index import build_index
from dtwin.notespace import NoteSpace, build_note_space
from dtwin.search import Searcher
from dtwin.vault import load_vault


def write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def searcher(tmp_path):
    v = tmp_path / "vault"
    spec = {"10. G/11 A/alpha": 2, "10. G/12 B/beta": 1, "00. C/03 Inbox/gamma": 1, "00. C/delta": 1}
    for rel, _ in spec.items():
        name = rel.split("/")[-1]
        write(v, rel + ".md", f"# {name}\n" + f"{name} 노트의 고유한 내용입니다. " * 25)
    notes = load_vault(Config(vault_path=v, exclude_folders=[])).notes
    emb = HashEmbedder()
    build_index(notes, emb, ChunkParams(300, 40, 30), tmp_path / "idx")
    return Searcher(tmp_path / "idx", emb)


def test_build_note_space(searcher):
    space = build_note_space(searcher)
    assert space.paths == sorted(space.paths) and len(space.paths) == 4
    assert np.allclose(np.linalg.norm(space.vectors, axis=1), 1.0)
    i = space.index["10. G/11 A/alpha.md"]
    assert space.domain(i, "top") == "10" and space.domain(i, "slot") == "10/11"
    j = space.index["00. C/delta.md"]                       # 슬롯 폴더가 없는 노트
    assert space.domain(j, "slot") == "00"


def test_domain_missing_top_folder_defaults_to_question_mark():
    space = NoteSpace(paths=["a.md"], titles=["a"], tops=[None], slots=[None], vectors=np.array([[1.0, 0.0]]))
    assert space.domain(0, "top") == "?"
