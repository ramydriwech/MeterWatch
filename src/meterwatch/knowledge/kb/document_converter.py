from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

CONVERTIBLE_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".xls", ".txt", ".md"}
INDEXED_DIRECTLY_EXTENSIONS = {".json"}


def _safe_name(value: str) -> str:
    return "".join(
        char if char.isalnum() or char in ("-", "_", ".") else "_"
        for char in value
    ).strip("_")


def _write_markdown(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _convert_pdf(source: Path, output_parent: Path) -> list[Path]:
    import pymupdf4llm

    pymupdf4llm.use_layout(False)
    markdown = pymupdf4llm.to_markdown(
        str(source),
        use_ocr=True,
        ocr_language="eng+fra",
        write_images=False,
        header=False,
        footer=False,
        show_progress=False,
    )
    output = output_parent / f"{source.stem}.md"
    _write_markdown(markdown, output)
    return [output]


def _convert_excel(source: Path, output_parent: Path) -> list[Path]:
    import pandas as pd

    engine = "openpyxl" if source.suffix.lower() == ".xlsx" else "xlrd"
    sheets = pd.read_excel(source, sheet_name=None, engine=engine)
    outputs: list[Path] = []

    for sheet_name, frame in sheets.items():
        if frame is None or frame.empty:
            continue
        table_markdown = frame.to_markdown(index=False)
        output = output_parent / f"{source.stem}__{_safe_name(str(sheet_name))}.md"
        header = (
            f"# {source.name} — sheet: {sheet_name}\n\n"
            f"- Source: `{source}`\n"
            f"- Rows exported: {len(frame)}\n\n"
        )
        _write_markdown(header + table_markdown, output)
        outputs.append(output)

    if not outputs:
        raise ValueError(f"No non-empty Excel sheets found in {source.name}")
    return outputs


def _convert_docx(source: Path, output_parent: Path) -> list[Path]:
    output = output_parent / f"{source.stem}.md"

    try:
        import pymupdf4llm

        markdown = pymupdf4llm.to_markdown(str(source))
        if markdown and markdown.strip():
            _write_markdown(markdown, output)
            return [output]
    except Exception:
        pass

    try:
        import mammoth
        from markdownify import markdownify as html_to_markdown

        with source.open("rb") as stream:
            html = mammoth.convert_to_html(stream).value
        markdown = html_to_markdown(html, heading_style="ATX", bullets="-")
        if markdown and markdown.strip():
            _write_markdown(markdown, output)
            return [output]
    except Exception:
        pass

    from docx import Document

    document = Document(str(source))
    parts: list[str] = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in document.tables:
        rows = [
            [cell.text.strip().replace("\n", " ") for cell in row.cells]
            for row in table.rows
        ]
        if not rows:
            continue
        header = rows[0]
        parts.append("| " + " | ".join(header) + " |")
        parts.append("| " + " | ".join(["---"] * len(header)) + " |")
        for row in rows[1:]:
            normalized = row + [""] * (len(header) - len(row))
            parts.append("| " + " | ".join(normalized[: len(header)]) + " |")

    markdown = "\n\n".join(parts).strip()
    if not markdown:
        raise ValueError(f"DOCX conversion produced no text for {source.name}")
    _write_markdown(markdown, output)
    return [output]


def _convert_text(source: Path, output_parent: Path) -> list[Path]:
    output = output_parent / f"{source.stem}.md"
    _write_markdown(
        source.read_text(encoding="utf-8", errors="replace"), output
    )
    return [output]


def _copy_markdown(source: Path, output_parent: Path) -> list[Path]:
    output = output_parent / source.name
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)
    return [output]


def _convert_one(source: Path, output_parent: Path) -> list[Path]:
    extension = source.suffix.lower()
    if extension == ".pdf":
        return _convert_pdf(source, output_parent)
    if extension in {".xlsx", ".xls"}:
        return _convert_excel(source, output_parent)
    if extension == ".docx":
        return _convert_docx(source, output_parent)
    if extension == ".txt":
        return _convert_text(source, output_parent)
    if extension == ".md":
        return _copy_markdown(source, output_parent)
    raise ValueError(f"Unsupported conversion extension: {extension}")


def convert_documents(*, source_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    """Convert product source documents to Markdown.

    JSON files are intentionally not converted because the FAISS indexer reads
    product rules/events JSON directly from raw/.
    """
    source_root = Path(source_dir).expanduser().resolve()
    output_root = Path(output_dir).expanduser().resolve()

    if not source_root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {source_root}")

    output_root.mkdir(parents=True, exist_ok=True)
    files = sorted(path for path in source_root.rglob("*") if path.is_file())

    converted: list[str] = []
    direct_json: list[str] = []
    skipped: list[str] = []
    failed: list[dict[str, str]] = []

    for source in files:
        relative = source.relative_to(source_root)
        extension = source.suffix.lower()

        if extension in INDEXED_DIRECTLY_EXTENSIONS:
            direct_json.append(str(relative))
            continue

        if extension not in CONVERTIBLE_EXTENSIONS:
            skipped.append(str(relative))
            continue

        output_parent = output_root / relative.parent
        try:
            outputs = _convert_one(source, output_parent)
            converted.extend(str(path.relative_to(output_root)) for path in outputs)
        except Exception as exc:
            failed.append(
                {
                    "source": str(relative),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    return {
        "source_directory": str(source_root),
        "output_directory": str(output_root),
        "source_file_count": len(files),
        "converted_count": len(converted),
        "converted": converted,
        "json_indexed_directly_count": len(direct_json),
        "json_indexed_directly": direct_json,
        "skipped_count": len(skipped),
        "skipped": skipped,
        "failed_count": len(failed),
        "failed": failed,
    }
