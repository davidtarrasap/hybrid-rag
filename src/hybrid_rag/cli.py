"""`hrag` command line."""

from pathlib import Path

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False)

DATA = Path("data")


@app.command()
def download(data: Path = DATA) -> None:
    """Download FinanceBench questions and the cited filings."""
    from hybrid_rag.download import download_all

    n_q, n_pdf, size = download_all(data)
    typer.echo(f"{n_q} questions, {n_pdf} PDFs, {size / 1e6:.0f} MB in {data}")


@app.command()
def parse(data: Path = DATA, device: str = "auto", threads: int = 16) -> None:
    """Parse every PDF with docling into data/parsed (cached per document)."""
    import time

    from hybrid_rag.parse import _converter, parse_pdf

    pdfs = sorted((data / "pdfs").glob("*.pdf"))
    converter = _converter(device, threads)
    for i, pdf in enumerate(pdfs, 1):
        t = time.time()
        blocks = parse_pdf(pdf, data / "parsed", converter=converter)
        typer.echo(f"[{i}/{len(pdfs)}] {pdf.stem}: {len(blocks)} blocks, {time.time() - t:.0f}s")


@app.command()
def validate_pages(data: Path = DATA) -> None:
    """Check every FinanceBench evidence page against the PDF text layer."""
    from hybrid_rag.download import load_questions
    from hybrid_rag.pages import validate_all
    from hybrid_rag.parse import page_texts

    evidence = [e for q in load_questions(data / "financebench.parquet") for e in q.evidence]
    pages = {d: page_texts(data / "pdfs" / f"{d}.pdf") for d in {e.doc_name for e in evidence}}
    report = validate_all(pages, evidence)
    typer.echo(
        f"{len(evidence)} evidence items: {report.matched} matched, "
        f"{len(report.shifted)} shifted, {len(report.unmatched)} unmatched"
    )
    for key, page in report.shifted.items():
        typer.echo(f"  shifted {key} -> {page}")
    for key in report.unmatched:
        typer.echo(f"  unmatched {key}")
    if report.shifted or report.unmatched:
        raise typer.Exit(1)


@app.command()
def ingest(data: Path = DATA, device: str = "cuda", only: str | None = None) -> None:
    """Chunk the parsed filings, embed them and load them into Postgres (per document)."""
    import time

    from hybrid_rag.chunking import chunk_document
    from hybrid_rag.db import apply_schema, connect
    from hybrid_rag.download import documents, load_questions
    from hybrid_rag.ingest import load_chunks
    from hybrid_rag.models import fake_models, load_embedder
    from hybrid_rag.parse import parse_pdf

    docs = documents(load_questions(data / "financebench.parquet"))
    if only:
        docs = [d for d in docs if d.doc_name == only]
    embedder = load_embedder(device)
    tokenizer = getattr(getattr(embedder, "model", None), "tokenizer", None)
    if fake_models() or tokenizer is None:

        def count(text: str) -> int:
            return len(text.split())
    else:

        def count(text: str) -> int:
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    with connect() as conn:
        apply_schema(conn)
        for i, doc in enumerate(docs, 1):
            t = time.time()
            blocks = parse_pdf(data / "pdfs" / f"{doc.doc_name}.pdf", data / "parsed")
            chunks = chunk_document(doc, blocks, count_tokens=count)
            n = load_chunks(conn, [doc], chunks, embedder)
            typer.echo(f"[{i}/{len(docs)}] {doc.doc_name}: {n} chunks, {time.time() - t:.0f}s")


@app.command()
def umap() -> None:
    """Compute the 2D map of every chunk."""
    from hybrid_rag.db import connect
    from hybrid_rag.ingest import compute_umap

    with connect() as conn:
        compute_umap(conn)
    typer.echo("map computed")


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo("hybrid-rag 0.1.0")
