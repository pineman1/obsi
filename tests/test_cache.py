from pathlib import Path

from dtwin.cache import JsonCache, make_key


def test_memory_cache_get_set():
    c = JsonCache()
    assert c.get("k1") is None
    c.set("k1", {"a": 1})
    assert c.get("k1") == {"a": 1}


def test_disk_cache_persists_and_skips_broken_lines(tmp_path):
    path = tmp_path / "c" / "cache.jsonl"
    c1 = JsonCache(path)
    c1.set("k1", {"a": 1})
    with open(path, "a", encoding="utf-8") as f:
        f.write('{"k": "broken", "v": \n')              # 중간에 끊긴 줄
    c2 = JsonCache(path)
    assert c2.get("k1") == {"a": 1} and c2.get("broken") is None


def test_disk_cache_missing_file_starts_empty(tmp_path):
    c = JsonCache(tmp_path / "nope.jsonl")
    assert c.get("x") is None


def test_make_key_deterministic_and_sensitive_to_args():
    assert make_key("a", 1) == make_key("a", 1)
    assert make_key("a", 1) != make_key("a", 2)
    assert make_key("a", 1) != make_key("a", "1")
