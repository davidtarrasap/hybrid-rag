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
def version() -> None:
    """Print the version."""
    typer.echo("hybrid-rag 0.1.0")
