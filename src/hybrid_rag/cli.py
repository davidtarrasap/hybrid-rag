"""`hrag` command line."""

import json
from pathlib import Path
from typing import Annotated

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
def parse(
    data: Path = DATA, device: str = "auto", threads: int = 16, limit: int | None = None
) -> None:
    """Parse the PDFs not yet in data/parsed with docling, at most `limit` per run."""
    import time

    from hybrid_rag.parse import _converter, parse_pdf, pending

    pdfs = pending(sorted((data / "pdfs").glob("*.pdf")), data / "parsed", limit)
    if not pdfs:
        typer.echo("nothing left to parse")
        return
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
def ingest(data: Path = DATA, device: str = "auto", only: str | None = None) -> None:
    """Chunk the parsed filings, embed them and load them into Postgres (per document)."""
    import time

    from hybrid_rag.chunking import chunk_document
    from hybrid_rag.db import apply_schema, connect
    from hybrid_rag.download import documents, load_questions
    from hybrid_rag.ingest import load_chunks
    from hybrid_rag.models import batch_device, load_embedder
    from hybrid_rag.parse import parse_pdf

    docs = documents(load_questions(data / "financebench.parquet"))
    if only:
        docs = [d for d in docs if d.doc_name == only]
    embedder = load_embedder(batch_device(device))
    with connect() as conn:
        apply_schema(conn)
        for i, doc in enumerate(docs, 1):
            t = time.time()
            blocks = parse_pdf(data / "pdfs" / f"{doc.doc_name}.pdf", data / "parsed")
            chunks = chunk_document(doc, blocks, count_tokens=embedder.count_tokens)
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
def eval_retrieval(
    data: Path = DATA,
    split_name: str = typer.Option("test", "--split"),
    configs: str = "bm25,dense,hybrid,hybrid_rerank",
    device: str = "auto",
    cases: Path = Path("cases/project.yaml"),
    include_unreviewed: bool = False,
) -> None:
    """Recall@k and MRR per config at page level, plus the leak gate (exit 1 on any leak)."""
    from hybrid_rag.db import connect
    from hybrid_rag.download import load_questions
    from hybrid_rag.eval_retrieval import leaks, metrics, run_retrieval, true_sectors
    from hybrid_rag.evalsets import load_project_cases, project_split, split
    from hybrid_rag.models import batch_device, load_embedder, load_reranker
    from hybrid_rag.pages import validate_all
    from hybrid_rag.parse import page_texts

    questions = load_questions(data / "financebench.parquet")
    dev, test = split(questions)
    chosen = dev if split_name == "dev" else test
    pdev, ptest = project_split(load_project_cases(cases, include_unreviewed))
    project = pdev if split_name == "dev" else ptest
    jobs = [(q.id, "admin", q.question) for q in chosen]
    jobs += [(c.id, c.user, c.question) for c in project]
    names = [c.strip() for c in configs.split(",")]
    device = batch_device(device)
    reranker = load_reranker(device) if "hybrid_rerank" in names else None
    out = Path("runs") / f"retrieval-{split_name}.jsonl"
    with connect() as conn:
        results = run_retrieval(conn, jobs, names, load_embedder(device), reranker, out)  # type: ignore[arg-type]
        truth = true_sectors(conn, {h.chunk_id for r in results for h in r.hits})
    evidence = {q.id: {(e.doc_name, e.page) for e in q.evidence} for q in chosen}
    pages = {
        d: page_texts(data / "pdfs" / f"{d}.pdf")
        for d in {doc for ev in evidence.values() for doc, _ in ev}
    }
    report = validate_all(pages, [e for q in chosen for e in q.evidence])
    table = metrics(results, evidence, report)
    typer.echo(f"{'config':15} {'n':>4} {'recall@5':>9} {'recall@10':>10} {'MRR':>6}")
    for name in names:
        m = table.get(name)
        if m:
            typer.echo(
                f"{name:15} {m['questions']:>4.0f} {m['recall@5']:>9.3f} {m['recall@10']:>10.3f}"
                f" {m['mrr']:>6.3f}"
            )
    found = leaks(results, truth)
    summary = {"split": split_name, "metrics": table, "leaks": [lk.model_dump() for lk in found]}
    (Path("runs") / f"retrieval-{split_name}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    typer.echo(f"leaks: {len(found)}")
    if found:
        raise typer.Exit(1)


@app.command()
def export_cases(
    data: Path = DATA,
    split_name: str = typer.Option("test", "--split"),
    cases: Path = Path("cases/project.yaml"),
    out: Path = Path("cases/generated"),
    include_unreviewed: bool = False,
) -> None:
    """Write harness case files (one per user) for a split."""
    from hybrid_rag.download import load_questions
    from hybrid_rag.evalsets import load_project_cases
    from hybrid_rag.export import export_cases as export

    paths = export(
        load_questions(data / "financebench.parquet"),
        load_project_cases(cases, include_unreviewed),
        split_name,
        out,
    )
    for p in paths:
        typer.echo(str(p))


@app.command()
def score_numeric(runs: list[Path], data: Path = DATA) -> None:
    """Share of numeric FinanceBench answers that state the reference figure, per run file."""
    from hybrid_rag.download import load_questions
    from hybrid_rag.numeric import matches

    questions = {q.id: q for q in load_questions(data / "financebench.parquet")}
    for path in runs:
        run = json.loads(path.read_text(encoding="utf-8"))
        hits = total = 0
        for case in run["cases"]:
            q = questions.get(case["case_id"])
            if q is None:
                continue
            for attempt in case["attempts"]:
                ok = matches(q.answer, attempt["trace"]["final_answer"], q.question)
                if ok is not None:
                    total += 1
                    hits += ok
        share = hits / total if total else 0.0
        typer.echo(f"{path.stem}: numeric match {hits}/{total} = {share:.0%}")


@app.command()
def faithfulness(run: Path, retrieval: Path, out: Path, user: str = "admin") -> None:
    """Judge whether the figures in a run's answers are in the excerpts they cite."""
    from agent_eval.judge import Judge
    from agent_eval.llm import client_from_env
    from agent_eval.runner import judge_run, load_run, save_run
    from hybrid_rag.db import connect
    from hybrid_rag.replay import Replay
    from hybrid_rag.review import faithfulness_run

    source = load_run(run)
    config = source.agent_spec.split("config=")[1].split("&")[0]
    replay = Replay(retrieval)
    with connect() as conn:
        selected, cases = faithfulness_run(
            source,
            lambda q: replay.hits(conn, user, q, config),  # type: ignore[arg-type]
        )
    judge = Judge(client_from_env("JUDGE"))
    judged = judge_run(selected, cases, judge, judge_model=judge.llm.model)
    save_run(judged, out)
    passed = sum(a.passed for a in judged.attempts)
    typer.echo(f"{judged.name}: {passed}/{len(judged.attempts)} answers with figures are faithful")


@app.command()
def score_sources(run: Path) -> None:
    """Share of the figures in a faithfulness run's answers that the cited excerpts state."""
    from agent_eval.runner import load_run
    from hybrid_rag.numeric import found_in

    counts = [
        found_in(c.attempts[0].trace.final_answer, (c.rubric or "").split("Cited excerpts:\n")[1])
        for c in load_run(run).cases
    ]
    found, total = sum(f for f, _ in counts), sum(t for _, t in counts)
    whole = sum(f == t for f, t in counts)
    typer.echo(f"{run.stem}: {found}/{total} figures are in the cited excerpts")
    typer.echo(f"{whole}/{len(counts)} answers have every figure in them")


@app.command()
def label_sheet(
    runs: list[Path],
    sheet: Annotated[Path, typer.Option()],
    sample: Annotated[Path, typer.Option()],
    per_cell: int = 4,
) -> None:
    """Draw a blind labelling sheet from fully judged runs (`evals judge --judge-all`)."""
    from agent_eval.runner import load_run, save_run
    from hybrid_rag.review import label_sample, render_sheet

    if sheet.exists():
        raise typer.BadParameter(f"{sheet} exists and may hold labels; move it first")
    picked = label_sample([load_run(r) for r in runs], per_cell)
    save_run(picked, sample)
    sheet.write_text(render_sheet(picked), encoding="utf-8")
    typer.echo(f"{len(picked.cases)} answers to label in {sheet}")


@app.command()
def read_labels(sheet: Path, sample: Path, out: Path) -> None:
    """Turn a filled sheet into labels for `evals calibrate`."""
    from agent_eval.runner import load_run
    from hybrid_rag.review import parse_sheet

    labels = parse_sheet(sheet.read_text(encoding="utf-8-sig"), load_run(sample))
    out.write_text("".join(lb.model_dump_json() + "\n" for lb in labels), encoding="utf-8")
    typer.echo(f"{len(labels)} labels saved in {out}")


@app.command()
def serve(host: str = "127.0.0.1", port: int = 8010) -> None:
    """Serve the API and the demo page (reranker on the GPU if there is one)."""
    import uvicorn

    uvicorn.run("hybrid_rag.api:app_from_env", factory=True, host=host, port=port)


@app.command()
def version() -> None:
    """Print the version."""
    typer.echo("hybrid-rag 0.1.0")
