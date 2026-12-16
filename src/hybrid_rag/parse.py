"""PDF parsing. docling gives structure (headings, Markdown tables) per page; pypdfium2 gives the
raw text layer, used only to validate FinanceBench evidence pages."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, TypeAdapter


class Block(BaseModel):
    page: int  # 0-indexed, like FinanceBench
    kind: Literal["text", "table", "heading"]
    text: str
    section: str | None = None


_BLOCKS = TypeAdapter(list[Block])


def page_texts(pdf: Path) -> dict[int, str]:
    import pypdfium2 as pdfium  # pyright: ignore[reportMissingImports]

    doc = pdfium.PdfDocument(str(pdf))
    try:
        return {i: doc[i].get_textpage().get_text_range() for i in range(len(doc))}
    finally:
        doc.close()


def _converter(device: str = "auto", threads: int = 16):
    from docling.datamodel.accelerator_options import AcceleratorOptions  # pyright: ignore[reportMissingImports]
    from docling.datamodel.base_models import InputFormat  # pyright: ignore[reportMissingImports]
    from docling.datamodel.pipeline_options import PdfPipelineOptions  # pyright: ignore[reportMissingImports]
    from docling.document_converter import DocumentConverter, PdfFormatOption  # pyright: ignore[reportMissingImports]

    opts = PdfPipelineOptions()
    opts.do_ocr = False  # SEC filings carry a text layer
    opts.do_table_structure = True
    opts.accelerator_options = AcceleratorOptions(num_threads=threads, device=device)
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def pending(pdfs: list[Path], cache_dir: Path, limit: int | None) -> list[Path]:
    """The documents without a cached parse, at most `limit` of them."""
    return [p for p in pdfs if not (cache_dir / f"{p.stem}.json").exists()][:limit]


def write_cache(path: Path, content: str) -> None:
    """Write through a temporary file, so a killed parse never leaves a truncated cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    partial.write_text(content, encoding="utf-8")
    partial.replace(path)


def parse_pdf(
    pdf: Path,
    cache_dir: Path,
    max_pages: tuple[int, int] | None = None,
    device: str = "auto",
    threads: int = 16,
    converter: object | None = None,
) -> list[Block]:
    """Blocks in reading order. `max_pages` is a 0-indexed [start, end) range (tests, timing).

    The result is cached as JSON in `cache_dir`; a cached document is never parsed again.
    Pass a `converter` from `_converter()` to reuse loaded models across documents.
    """
    cache = cache_dir / f"{pdf.stem}.json"
    if cache.exists():
        return _BLOCKS.validate_json(cache.read_bytes())

    from docling_core.types.doc.items.node import DocItem  # pyright: ignore[reportMissingImports]
    from docling_core.types.doc.items.table.table import (  # pyright: ignore[reportMissingImports]
        TableItem,
    )
    from docling_core.types.doc.items.text import (  # pyright: ignore[reportMissingImports]
        SectionHeaderItem,
        TextItem,
    )
    from docling_core.types.doc.labels import DocItemLabel  # pyright: ignore[reportMissingImports]

    kwargs = {}
    if max_pages is not None:
        kwargs["page_range"] = (max_pages[0] + 1, max_pages[1])  # docling: 1-indexed, inclusive
    conv = converter if converter is not None else _converter(device, threads)
    doc = conv.convert(pdf, **kwargs).document  # type: ignore[attr-defined]

    blocks: list[Block] = []
    section: str | None = None
    skip = {DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER}
    for item, _level in doc.iterate_items():
        if not isinstance(item, DocItem) or not item.prov or item.label in skip:
            continue
        page = item.prov[0].page_no - 1
        if isinstance(item, TableItem):
            text = item.export_to_markdown(doc=doc).strip()
            if text:
                blocks.append(Block(page=page, kind="table", text=text, section=section))
        elif isinstance(item, SectionHeaderItem) or (
            isinstance(item, TextItem) and item.label == DocItemLabel.TITLE
        ):
            section = item.text.strip() or section
            blocks.append(Block(page=page, kind="heading", text=item.text.strip(), section=section))
        elif isinstance(item, TextItem) and item.text.strip():
            blocks.append(Block(page=page, kind="text", text=item.text.strip(), section=section))

    write_cache(cache, json.dumps([b.model_dump() for b in blocks]))
    return blocks
