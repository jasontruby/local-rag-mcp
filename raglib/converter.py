"""Multi-format document converters producing clean canonical Markdown.

Supported formats:
  - Markdown / plain text: .md, .markdown, .txt
  - reStructuredText:      .rst
  - HTML / XHTML:          .html, .htm, .xhtml
  - PDF:                   .pdf (PyMuPDF heading/code extraction + Calibre fallback)
  - EPUB:                  .epub (EbookLib spine extraction + Calibre fallback)
  - Word:                  .docx (python-docx in reading order with tables & code)
  - Legacy / e-book:       .mobi, .azw, .azw3, .doc, .rtf, .odt, .lit, .fb2 (Calibre)
"""

from __future__ import annotations

import os
import re
import shutil
import statistics
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable

from ebooklib import ITEM_DOCUMENT, epub

from .markdown_clean import (
    clean_markdown,
    decode_bytes_safe,
    html_to_clean_markdown,
    parse_frontmatter,
)
from .models import ConversionResult

SUPPORTED_EXTENSIONS = {
    ".md", ".markdown", ".txt", ".rst",
    ".html", ".htm", ".xhtml",
    ".pdf", ".epub", ".docx",
    ".mobi", ".azw", ".azw3", ".doc", ".rtf", ".odt", ".lit", ".fb2",
}

CALIBRE_EXTENSIONS = {".mobi", ".azw", ".azw3", ".doc", ".rtf", ".odt", ".lit", ".fb2"}

_MONO_FONT_HINTS = (
    "mono", "courier", "consolas", "menlo", "monaco", "inconsolata",
    "fira code", "firacode", "jetbrains", "source code", "sourcecode",
    "cmtt", "tt", "fixed", "hack", "lucida console", "sfmono", "cascadia",
)


def find_calibre(configured_path: str | None = None) -> str | None:
    """Locate Calibre's ebook-convert binary."""
    if configured_path and Path(configured_path).exists():
        return str(configured_path)
    which = shutil.which("ebook-convert")
    if which:
        return which
    candidates = [
        Path(r"C:\Program Files\Calibre2\ebook-convert.exe"),
        Path(r"C:\Program Files (x86)\Calibre2\ebook-convert.exe"),
        Path("/Applications/calibre.app/Contents/MacOS/ebook-convert"),
        Path("/usr/bin/ebook-convert"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    return None


def _is_mono_font(font_name: str) -> bool:
    low = (font_name or "").lower()
    if not low:
        return False
    return any(hint in low for hint in _MONO_FONT_HINTS)


def _convert_markdown_or_text(path: Path) -> ConversionResult:
    raw = decode_bytes_safe(path.read_bytes())
    meta, body = parse_frontmatter(raw)
    title = str(meta.get("title") or "").strip()
    author = str(meta.get("author") or "").strip()
    if not title:
        for line in body.splitlines():
            m = re.match(r"^#\s+(.+)$", line.strip())
            if m:
                title = m.group(1).strip()
                break
    if not title:
        title = path.stem.replace("-", " ").replace("_", " ").strip().title()
    return ConversionResult(
        title=title,
        author=author,
        markdown=clean_markdown(body),
        source_format=path.suffix.lower().lstrip("."),
        converter_used="text",
        extra_metadata=meta,
    )


def _convert_rst(path: Path) -> ConversionResult:
    raw = decode_bytes_safe(path.read_bytes()).replace("\r\n", "\n").replace("\r", "\n")
    lines = raw.split("\n")
    out: list[str] = []
    title = ""
    char_to_level: dict[str, int] = {}
    i = 0

    while i < len(lines):
        line = lines[i]
        # Convert `.. code-block:: lang` directives to fenced blocks
        m_code = re.match(r"^\s*\.\.\s+(?:code-block|code|sourcecode)::\s*(\S*)\s*$", line)
        if m_code:
            lang = m_code.group(1).strip()
            i += 1
            # Skip option lines like :linenos:
            while i < len(lines) and (not lines[i].strip() or lines[i].lstrip().startswith(":")):
                i += 1
            code_lines: list[str] = []
            base_indent: int | None = None
            while i < len(lines):
                cur = lines[i]
                if not cur.strip():
                    code_lines.append("")
                    i += 1
                    continue
                indent = len(cur) - len(cur.lstrip())
                if base_indent is None:
                    if indent == 0:
                        break
                    base_indent = indent
                if indent < base_indent:
                    break
                code_lines.append(cur[base_indent:])
                i += 1
            while code_lines and code_lines[-1] == "":
                code_lines.pop()
            out.append(f"```{lang}")
            out.extend(code_lines)
            out.append("```")
            out.append("")
            continue

        # Convert underlined section headings
        if (
            i + 1 < len(lines)
            and line.strip()
            and re.match(r"^[=\-~^\"'`#*+:._]{3,}$", lines[i + 1].strip())
            and len(lines[i + 1].strip()) >= len(line.strip()) - 2
        ):
            ch = lines[i + 1].strip()[0]
            if ch not in char_to_level:
                char_to_level[ch] = min(6, len(char_to_level) + 1)
            level = char_to_level[ch]
            heading_text = line.strip()
            if level == 1 and not title:
                title = heading_text
            out.append(f"{'#' * level} {heading_text}")
            out.append("")
            i += 2
            continue

        # Convert RST double-backtick inline code to single backtick
        line = re.sub(r"``([^`]+)``", r"`\1`", line)
        out.append(line)
        i += 1

    if not title:
        title = path.stem.replace("-", " ").replace("_", " ").strip().title()
    return ConversionResult(
        title=title,
        markdown=clean_markdown("\n".join(out)),
        source_format="rst",
        converter_used="rst",
    )


def _convert_html(path: Path) -> ConversionResult:
    html = decode_bytes_safe(path.read_bytes())
    md, title, author = html_to_clean_markdown(html, select_main=True)
    if not md.strip():
        md, title2, author2 = html_to_clean_markdown(html, select_main=False)
        title = title or title2
        author = author or author2
    if not title:
        title = path.stem.replace("-", " ").replace("_", " ").strip().title()
    return ConversionResult(
        title=title,
        author=author,
        markdown=md,
        source_format=path.suffix.lower().lstrip("."),
        converter_used="beautifulsoup+markdownify",
    )


def _convert_pdf_pymupdf(path: Path) -> ConversionResult:
    import pymupdf as fitz  # PyMuPDF

    doc = fitz.open(str(path))
    warnings: list[str] = []
    try:
        meta = doc.metadata or {}
        title = (meta.get("title") or "").strip()
        author = (meta.get("author") or "").strip()

        page_blocks: list[list[tuple[float, bool, bool, str, float, float]]] = []
        all_body_sizes: list[float] = []
        header_footer_counter: Counter[str] = Counter()
        num_pages = len(doc)

        for page in doc:
            page_h = page.rect.height or 800.0
            d = page.get_text("dict")
            blocks_out: list[tuple[float, bool, bool, str, float, float]] = []
            seen_hf: set[str] = set()

            for block in d.get("blocks", []):
                if block.get("type") != 0:
                    continue
                bbox = block.get("bbox", (0, 0, 0, 0))
                y0, y1 = float(bbox[1]), float(bbox[3])
                lines_text: list[str] = []
                sizes: list[float] = []
                bold_chars = 0
                mono_chars = 0
                total_chars = 0

                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    line_parts: list[str] = []
                    for sp in spans:
                        txt = sp.get("text", "")
                        if not txt:
                            continue
                        line_parts.append(txt)
                        n = len(txt.strip())
                        if n > 0:
                            sz = float(sp.get("size", 10.0))
                            sizes.append(sz)
                            total_chars += n
                            flags = int(sp.get("flags", 0))
                            font = str(sp.get("font", ""))
                            if (flags & 16) or ("bold" in font.lower()):
                                bold_chars += n
                            if _is_mono_font(font):
                                mono_chars += n
                    if line_parts:
                        lines_text.append("".join(line_parts).rstrip())

                text = "\n".join(lines_text).strip()
                if not text:
                    continue
                avg_size = statistics.median(sizes) if sizes else 10.0
                is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.65
                is_mono = total_chars > 0 and (mono_chars / total_chars) >= 0.70

                # Track candidate repeated header/footer strings near top/bottom margins
                if num_pages >= 4 and (y0 < page_h * 0.09 or y1 > page_h * 0.91):
                    norm = re.sub(r"\d+", "#", " ".join(text.split()))
                    if len(norm) <= 100 and norm not in seen_hf:
                        seen_hf.add(norm)
                        header_footer_counter[norm] += 1

                if not is_mono and total_chars >= 15:
                    all_body_sizes.append(round(avg_size, 1))
                blocks_out.append((avg_size, is_bold, is_mono, text, y0, y1))

            page_blocks.append(blocks_out)

        body_size = statistics.median(all_body_sizes) if all_body_sizes else 10.5
        repeated_hf = {
            norm for norm, count in header_footer_counter.items()
            if num_pages >= 4 and count >= max(3, int(num_pages * 0.30))
        }

        md_parts: list[str] = []
        in_code_buf: list[str] = []

        def flush_code() -> None:
            if in_code_buf:
                md_parts.append("```\n" + "\n".join(in_code_buf).rstrip() + "\n```")
                in_code_buf.clear()

        for blocks in page_blocks:
            for avg_size, is_bold, is_mono, text, y0, y1 in blocks:
                if repeated_hf and (len(text) <= 120):
                    norm = re.sub(r"\d+", "#", " ".join(text.split()))
                    if norm in repeated_hf:
                        continue

                if is_mono:
                    in_code_buf.append(text)
                    continue
                flush_code()

                one_line = " ".join(text.split())
                ratio = avg_size / body_size if body_size > 0 else 1.0
                looks_like_heading = (
                    len(one_line) <= 120
                    and not one_line.endswith((".", ",", ";"))
                    and (ratio >= 1.15 or (is_bold and ratio >= 1.03 and len(one_line) <= 85))
                )
                if looks_like_heading:
                    if ratio >= 1.65:
                        lvl = 1
                    elif ratio >= 1.38:
                        lvl = 2
                    elif ratio >= 1.18:
                        lvl = 3
                    else:
                        lvl = 4
                    md_parts.append(f"{'#' * lvl} {one_line}")
                    if lvl == 1 and not title:
                        title = one_line
                else:
                    md_parts.append(text)

        flush_code()
        raw_md = "\n\n".join(md_parts)
        cleaned = clean_markdown(raw_md, is_pdf=True, strip_pagination=True)
        if num_pages >= 3 and len(cleaned.strip()) < 150:
            warnings.append("PDF yielded very little text; it may be scanned/image-only and require OCR.")
        if not title:
            title = path.stem.replace("-", " ").replace("_", " ").strip().title()
        return ConversionResult(
            title=title,
            author=author,
            markdown=cleaned,
            source_format="pdf",
            converter_used="pymupdf",
            warnings=warnings,
            extra_metadata={"pages": num_pages},
        )
    finally:
        doc.close()


def _convert_epub(path: Path) -> ConversionResult:
    book = epub.read_epub(str(path), options={"ignore_ncx": True})
    title = ""
    author = ""
    t_meta = book.get_metadata("DC", "title")
    if t_meta:
        title = str(t_meta[0][0]).strip()
    a_meta = book.get_metadata("DC", "creator")
    if a_meta:
        author = str(a_meta[0][0]).strip()

    # Follow reading order via spine when available
    items_by_id = {item.get_id(): item for item in book.get_items_of_type(ITEM_DOCUMENT)}
    ordered_items = []
    for entry in book.spine:
        item_id = entry[0] if isinstance(entry, tuple) else entry
        if item_id in items_by_id:
            ordered_items.append(items_by_id.pop(item_id))
    ordered_items.extend(items_by_id.values())

    sections: list[str] = []
    for item in ordered_items:
        content = item.get_content()
        if not content:
            continue
        html = decode_bytes_safe(content)
        md, ch_title, _ = html_to_clean_markdown(html, select_main=False)
        md = md.strip()
        if not md or len(md) < 15:
            continue
        if not title and ch_title:
            title = ch_title
        sections.append(md)

    combined = clean_markdown("\n\n---\n\n".join(sections))
    if not title:
        title = path.stem.replace("-", " ").replace("_", " ").strip().title()
    return ConversionResult(
        title=title,
        author=author,
        markdown=combined,
        source_format="epub",
        converter_used="ebooklib+markdownify",
        extra_metadata={"chapters": len(sections)},
    )


def _format_docx_table(table) -> str:
    rows: list[list[str]] = []
    for row in table.rows:
        cells = [" ".join(cell.text.split()).replace("|", "\\|") for cell in row.cells]
        rows.append(cells)
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    rows = [r + [""] * (col_count - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(rows[0]) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for r in rows[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _convert_docx(path: Path) -> ConversionResult:
    from docx import Document
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    title = (doc.core_properties.title or "").strip()
    author = (doc.core_properties.author or "").strip()

    def iter_blocks(parent) -> Iterable[Paragraph | Table]:
        body = parent.element.body
        for child in body.iterchildren():
            if isinstance(child, CT_P):
                yield Paragraph(child, parent)
            elif isinstance(child, CT_Tbl):
                yield Table(child, parent)

    parts: list[str] = []
    code_buf: list[str] = []

    def flush_code() -> None:
        if code_buf:
            parts.append("```\n" + "\n".join(code_buf).rstrip() + "\n```")
            code_buf.clear()

    for block in iter_blocks(doc):
        if isinstance(block, Table):
            flush_code()
            tbl = _format_docx_table(block)
            if tbl:
                parts.append(tbl)
            continue

        style_name = (block.style.name if block.style else "") or ""
        style_low = style_name.lower()
        text = block.text.rstrip()
        if not text.strip():
            if code_buf:
                code_buf.append("")
            continue

        if "code" in style_low or "verbatim" in style_low:
            code_buf.append(text)
            continue

        # Detect all-monospace paragraphs as code blocks
        runs = [r for r in block.runs if r.text.strip()]
        if runs and all(_is_mono_font((r.font.name or "")) for r in runs):
            code_buf.append(text)
            continue

        flush_code()
        s = text.strip()
        if style_low == "title":
            parts.append(f"# {s}")
            if not title:
                title = s
        elif style_low.startswith("heading"):
            m = re.search(r"(\d+)", style_low)
            lvl = min(6, max(1, int(m.group(1)))) if m else 2
            parts.append(f"{'#' * lvl} {s}")
            if lvl == 1 and not title:
                title = s
        elif "list bullet" in style_low:
            parts.append(f"- {s}")
        elif "list number" in style_low:
            parts.append(f"1. {s}")
        elif "quote" in style_low:
            parts.append(f"> {s}")
        else:
            parts.append(s)

    flush_code()
    cleaned = clean_markdown("\n\n".join(parts))
    if not title:
        title = path.stem.replace("-", " ").replace("_", " ").strip().title()
    return ConversionResult(
        title=title,
        author=author,
        markdown=cleaned,
        source_format="docx",
        converter_used="python-docx",
    )


def _convert_via_calibre(
    path: Path,
    *,
    calibre_path: str | None,
    staging_dir: Path,
) -> ConversionResult:
    exe = find_calibre(calibre_path)
    if not exe:
        raise RuntimeError(
            f"Calibre ebook-convert is required to convert '{path.suffix}' files, "
            "but it was not found. Install Calibre or set converter.calibre_path in config.yaml."
        )

    staging_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(staging_dir)) as tmp:
        out_epub = Path(tmp) / f"{path.stem}.epub"
        cmd = [exe, str(path), str(out_epub)]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=300,
            shell=False,
        )
        if proc.returncode != 0 or not out_epub.exists():
            # Fallback to plain UTF-8 txt conversion via Calibre
            out_txt = Path(tmp) / f"{path.stem}.txt"
            proc2 = subprocess.run(
                [exe, str(path), str(out_txt)],
                capture_output=True,
                text=True,
                timeout=300,
                shell=False,
            )
            if proc2.returncode != 0 or not out_txt.exists():
                err = (proc.stderr or proc.stdout or proc2.stderr or "").strip()
                raise RuntimeError(f"Calibre conversion failed for {path.name}: {err[:600]}")
            res = _convert_markdown_or_text(out_txt)
            res.source_format = path.suffix.lower().lstrip(".")
            res.converter_used = "calibre->txt"
            return res

        res = _convert_epub(out_epub)
        res.source_format = path.suffix.lower().lstrip(".")
        res.converter_used = "calibre->epub"
        return res


def convert_file(
    path: str | Path,
    *,
    calibre_path: str | None = None,
    staging_dir: str | Path | None = None,
) -> ConversionResult:
    """Convert any supported document into clean canonical Markdown."""
    file_path = Path(path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()
    stage = Path(staging_dir) if staging_dir else Path(tempfile.gettempdir())

    if ext in (".md", ".markdown", ".txt"):
        return _convert_markdown_or_text(file_path)
    if ext == ".rst":
        return _convert_rst(file_path)
    if ext in (".html", ".htm", ".xhtml"):
        return _convert_html(file_path)
    if ext == ".docx":
        return _convert_docx(file_path)
    if ext == ".pdf":
        try:
            res = _convert_pdf_pymupdf(file_path)
            if res.markdown.strip():
                return res
        except Exception as exc:
            if find_calibre(calibre_path):
                res = _convert_via_calibre(file_path, calibre_path=calibre_path, staging_dir=stage)
                res.warnings.append(f"Used Calibre fallback after PyMuPDF error: {exc}")
                return res
            raise
        if find_calibre(calibre_path):
            return _convert_via_calibre(file_path, calibre_path=calibre_path, staging_dir=stage)
        return res
    if ext == ".epub":
        try:
            res = _convert_epub(file_path)
            if res.markdown.strip():
                return res
        except Exception as exc:
            if find_calibre(calibre_path):
                res = _convert_via_calibre(file_path, calibre_path=calibre_path, staging_dir=stage)
                res.warnings.append(f"Used Calibre fallback after EbookLib error: {exc}")
                return res
            raise
        return res
    if ext in CALIBRE_EXTENSIONS:
        return _convert_via_calibre(file_path, calibre_path=calibre_path, staging_dir=stage)

    # Last-resort check: try Calibre if installed
    if find_calibre(calibre_path):
        return _convert_via_calibre(file_path, calibre_path=calibre_path, staging_dir=stage)

    raise ValueError(
        f"Unsupported file format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )
