from pathlib import Path

from hybrid_rag.parse import pending, write_cache


def test_pending_skips_cached_documents_and_honours_the_limit(tmp_path: Path) -> None:
    pdfs = [tmp_path / f"{n}.pdf" for n in "ABCD"]
    cache = tmp_path / "parsed"
    cache.mkdir()
    (cache / "B.json").write_text("[]", encoding="utf-8")
    assert [p.stem for p in pending(pdfs, cache, None)] == ["A", "C", "D"]
    assert [p.stem for p in pending(pdfs, cache, 2)] == ["A", "C"]


def test_cache_is_written_whole_or_not_at_all(tmp_path: Path) -> None:
    target = tmp_path / "parsed" / "A.json"
    write_cache(target, "[]")
    assert target.read_text(encoding="utf-8") == "[]"
    assert [p.name for p in target.parent.iterdir()] == ["A.json"]
