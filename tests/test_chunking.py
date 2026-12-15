from hybrid_rag.chunking import chunk_document
from hybrid_rag.download import Document
from hybrid_rag.parse import Block

DOC = Document(
    doc_name="ACME_2018_10K", company="Acme", doc_type="10k", doc_period=2018, sector="Industrials"
)


def words(n: int, start: int = 0) -> str:
    return " ".join(f"w{i}" for i in range(start, start + n))


def count(text: str) -> int:
    return len(text.split())


def test_chunks_never_cross_pages() -> None:
    blocks = [
        Block(page=1, kind="text", text=words(30)),
        Block(page=2, kind="text", text=words(30)),
    ]
    chunks = chunk_document(DOC, blocks, count_tokens=count, target_tokens=400)
    assert [c.page for c in chunks] == [1, 2]


def test_table_stays_whole_when_small() -> None:
    table = "| a | b |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |"
    blocks = [
        Block(page=3, kind="text", text=words(20)),
        Block(page=3, kind="table", text=table),
        Block(page=3, kind="text", text=words(20, 100)),
    ]
    chunks = chunk_document(DOC, blocks, count_tokens=count)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1 and tables[0].text == table


def test_huge_table_split_by_rows_repeating_header() -> None:
    rows = "\n".join(f"| r{i} | {words(10)} |" for i in range(200))
    table = f"| name | value |\n|---|---|\n{rows}"
    chunks = chunk_document(
        DOC, [Block(page=4, kind="table", text=table)], count_tokens=count, max_table_tokens=300
    )
    assert len(chunks) > 1
    for c in chunks:
        assert c.text.startswith("| name | value |\n|---|---|\n")
        assert count(c.text) <= 300 + 20  # one row may overflow the budget a little
        assert c.page == 4
    body = [line for c in chunks for line in c.text.splitlines()[2:]]
    assert body == rows.splitlines()


def test_prose_respects_target_and_overlap() -> None:
    blocks = [Block(page=5, kind="text", text=words(50, i * 50)) for i in range(20)]  # 1000 words
    chunks = chunk_document(DOC, blocks, count_tokens=count, target_tokens=400, overlap_tokens=50)
    assert len(chunks) == 3
    assert all(count(c.text) <= 450 for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert second[:50] == first[-50:]


def test_header_has_company_type_period_section() -> None:
    blocks = [
        Block(page=6, kind="heading", text="Liquidity", section="Liquidity"),
        Block(page=6, kind="text", text=words(10), section="Liquidity"),
    ]
    [chunk] = chunk_document(DOC, blocks, count_tokens=count)
    assert chunk.header == "Acme | 10k | FY2018 | Liquidity"
    assert chunk.doc_name == "ACME_2018_10K"
    assert "Liquidity" in chunk.text  # the heading stays in the text it introduces
