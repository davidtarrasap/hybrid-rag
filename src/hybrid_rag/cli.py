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
def version() -> None:
    """Print the version."""
    typer.echo("hybrid-rag 0.1.0")
