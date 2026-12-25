"""Markdown normalization, YAML frontmatter, HTML-to-Markdown, and token counting."""

from __future__ import annotations

import hashlib
import re
import warnings
from collections import Counter
from typing import Any
from urllib.parse import urljoin, urlparse

import yaml
from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning
from markdownify import MarkdownConverter

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

try:
    import tiktoken

    _ENCODING = None
except ImportError:
    tiktoken = None  # type: ignore[assignment]
    _ENCODING = None

_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}

_FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.DOTALL)
_FENCE_OPEN_RE = re.compile(r"^([ \t]*)(`{3,}|~{3,})(.*)$")
_PAGE_NUMBER_RE = re.compile(
    r"^(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-|\[\d+\]|\d{1,5})$",
    re.IGNORECASE,
)
_HEADING_RE = re.compile(r"^#{1,6}\s+")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
_BLOCKQUOTE_RE = re.compile(r"^\s*>")
_TABLE_LINE_RE = re.compile(r"^\s*\|")
_HR_RE = re.compile(r"^\s*(?:[-*_]\s*){3,}$")

_BOILERPLATE_TAGS = ("script", "style", "noscript", "svg", "canvas", "iframe", "template", "form")
_BOILERPLATE_SELECTORS = (
    "nav",
    "footer",
    ".sidebar",
    ".sphinxsidebar",
    ".wy-nav-side",
    ".wy-breadcrumbs",
    ".breadcrumb",
    ".breadcrumbs",
    ".headerlink",
    ".edit-page",
    ".page-navigation",
    ".prev-next",
    ".cookie-banner",
    "#cookie-banner",
    ".toc",
    "#table-of-contents",
    "[role='navigation']",
    "[role='banner']",
    "[role='contentinfo']",
    ".md-sidebar",
    ".md-header",
    ".md-footer",
    ".docsearch",
)

_LANG_CLASS_RE = re.compile(
    r"(?:language|lang|highlight|sourceCode)[-_]?([a-zA-Z0-9+#._-]+)", re.IGNORECASE
)
_LANG_ALIASES = {
    "py": "python",
    "python3": "python",
    "js": "javascript",
    "mjs": "javascript",
    "cjs": "javascript",
    "ts": "typescript",
    "sh": "bash",
    "shell": "bash",
    "console": "bash",
    "rs": "rust",
    "golang": "go",
    "c++": "cpp",
    "cxx": "cpp",
    "cc": "cpp",
    "htm": "html",
    "yml": "yaml",
    "md": "markdown",
    "text": "",
    "none": "",
    "default": "",
    "plain": "",
    "plaintext": "",
}


def slugify(text: str, max_len: int = 72) -> str:
    """Create a filesystem-safe, lowercase ASCII slug safe on Windows."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    if not cleaned:
        cleaned = "document"
    cleaned = cleaned[:max_len].strip("-") or "document"
    if cleaned.upper() in _WINDOWS_RESERVED:
        cleaned = f"{cleaned}-doc"
    return cleaned


def compute_sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def compute_sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken (cl100k_base), falling back cleanly offline."""
    global _ENCODING
    if not text:
        return 0
    if tiktoken is not None:
        try:
            if _ENCODING is None:
                _ENCODING = tiktoken.get_encoding("cl100k_base")
            return len(_ENCODING.encode(text, disallowed_special=()))
        except Exception:
            pass
    # Fallback approximation (~4 chars per token for prose/code mix)
    return max(1, (len(text) + 3) // 4)


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split optional YAML frontmatter from Markdown body."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    m = _FRONTMATTER_RE.match(normalized)
    if not m:
        return {}, normalized
    try:
        meta = yaml.safe_load(m.group(1))
        if not isinstance(meta, dict):
            return {}, normalized
        return meta, m.group(2)
    except yaml.YAMLError:
        return {}, normalized


def render_frontmatter(metadata: dict[str, Any], body: str) -> str:
    """Serialize YAML frontmatter + normalized Markdown body."""
    ordered = {k: v for k, v in metadata.items() if v is not None and v != "" and v != []}
    fm = yaml.safe_dump(
        ordered,
        sort_keys=False,
        allow_unicode=True,
        width=100,
    ).strip()
    clean_body = body.strip()
    return f"---\n{fm}\n---\n\n{clean_body}\n"


def decode_bytes_safe(data: bytes) -> str:
    """Decode arbitrary text bytes cleanly without crashing on odd encodings."""
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            pass
    try:
        from charset_normalizer import from_bytes

        best = from_bytes(data).best()
        if best is not None:
            return str(best)
    except Exception:
        pass
    return data.decode("cp1252", errors="replace")


def _normalize_unicode_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "").replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    text = text.replace("\u00ad", "")  # soft hyphen
    text = text.replace("\xa0", " ")  # NBSP
    # Strip ASCII control characters except tab and newline
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    return text


def _split_code_fences(lines: list[str]) -> list[tuple[bool, list[str]]]:
    """Partition lines into (is_code_block, block_lines) segments."""
    segments: list[tuple[bool, list[str]]] = []
    buf: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in lines:
        m = _FENCE_OPEN_RE.match(line)
        if not in_fence:
            if m:
                if buf:
                    segments.append((False, buf))
                    buf = []
                in_fence = True
                fence_char = m.group(2)[0]
                fence_len = len(m.group(2))
                buf = [line]
            else:
                buf.append(line)
        else:
            buf.append(line)
            stripped = line.lstrip()
            if (
                stripped
                and stripped[0] == fence_char
                and len(stripped.rstrip()) >= fence_len
                and set(stripped.rstrip()) == {fence_char}
            ):
                segments.append((True, buf))
                buf = []
                in_fence = False
                fence_char = ""
                fence_len = 0

    if buf:
        segments.append((in_fence, buf))
    return segments


def _dehyphenate_prose(lines: list[str]) -> list[str]:
    """Join end-of-line hyphenated words typical of PDF extraction."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if (
            i + 1 < len(lines)
            and re.search(r"[A-Za-z]{2,}-$", line)
            and re.match(r"^[a-z]{2,}\b", lines[i + 1].lstrip())
        ):
            nxt = lines[i + 1].lstrip()
            first_word, rest = (nxt.split(" ", 1) + [""])[:2]
            out.append(line[:-1] + first_word + (f" {rest}" if rest else ""))
            i += 2
        else:
            out.append(line)
            i += 1
    return out


def _strip_repeated_noise(lines: list[str]) -> list[str]:
    """Remove standalone page numbers and suspiciously repeated short lines."""
    counts = Counter(
        line.strip()
        for line in lines
        if 3 <= len(line.strip()) <= 80
        and not line.lstrip().startswith(("#", "-", "*", ">", "|", "`"))
    )
    repeated = {s for s, c in counts.items() if c >= 6 and len(s.split()) <= 10}
    cleaned: list[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            cleaned.append("")
            continue
        if _PAGE_NUMBER_RE.match(s) and len(s) <= 20:
            # Keep single-digit standalone lines only if unlikely to be a page number?
            # Outside code blocks, a bare line "42" or "Page 3 of 10" is almost always pagination.
            continue
        if s in repeated:
            continue
        cleaned.append(line.rstrip())
    return cleaned


def _reflow_pdf_paragraphs(lines: list[str]) -> list[str]:
    """Merge hard-wrapped prose lines from PDFs while protecting Markdown structure."""
    out: list[str] = []
    para_buf: list[str] = []

    def flush_para() -> None:
        if para_buf:
            out.append(" ".join(p.strip() for p in para_buf))
            para_buf.clear()

    def is_structural(s: str) -> bool:
        return bool(
            _HEADING_RE.match(s)
            or _LIST_ITEM_RE.match(s)
            or _BLOCKQUOTE_RE.match(s)
            or _TABLE_LINE_RE.match(s)
            or _HR_RE.match(s)
        )

    for line in lines:
        s = line.strip()
        if not s:
            flush_para()
            out.append("")
            continue
        if is_structural(s):
            flush_para()
            out.append(line.rstrip())
            continue
        if para_buf:
            prev = para_buf[-1]
            # Preserve intentional breaks after colon-ended lead-ins
            if prev.endswith(":"):
                flush_para()
                para_buf.append(s)
            elif prev.endswith("-") and re.match(r"^[a-z]", s):
                para_buf[-1] = prev[:-1] + s
            else:
                para_buf.append(s)
        else:
            para_buf.append(s)

    flush_para()
    return out


def clean_markdown(text: str, *, is_pdf: bool = False, strip_pagination: bool = False) -> str:
    """Normalize Markdown cleanly while preserving fenced code blocks verbatim."""
    normalized = _normalize_unicode_text(text)
    segments = _split_code_fences(normalized.split("\n"))

    result_lines: list[str] = []
    for is_code, seg_lines in segments:
        if is_code:
            # Ensure blank line before code block
            if result_lines and result_lines[-1] != "":
                result_lines.append("")
            result_lines.extend(line.rstrip() for line in seg_lines)
            result_lines.append("")
            continue

        prose = [line.rstrip() for line in seg_lines]
        if is_pdf or strip_pagination:
            prose = _strip_repeated_noise(prose)
        if is_pdf:
            prose = _dehyphenate_prose(prose)
            prose = _reflow_pdf_paragraphs(prose)

        for line in prose:
            if _HEADING_RE.match(line):
                if result_lines and result_lines[-1] != "":
                    result_lines.append("")
                # Normalize heading whitespace
                line = re.sub(r"^(#{1,6})\s+", r"\1 ", line).rstrip()
                # Strip trailing closing hashes like "### Title ###"
                line = re.sub(r"\s+#+\s*$", "", line)
                result_lines.append(line)
                result_lines.append("")
            else:
                result_lines.append(line)

    # Collapse 3+ consecutive blank lines down to 1 blank line (standard clean Markdown)
    collapsed: list[str] = []
    blank_run = 0
    in_fence = False
    fence_char = ""
    fence_len = 0
    for line in result_lines:
        m = _FENCE_OPEN_RE.match(line)
        if not in_fence and m:
            in_fence = True
            fence_char = m.group(2)[0]
            fence_len = len(m.group(2))
            blank_run = 0
            collapsed.append(line)
            continue
        if in_fence:
            collapsed.append(line)
            stripped = line.lstrip()
            if (
                stripped
                and stripped[0] == fence_char
                and len(stripped.rstrip()) >= fence_len
                and set(stripped.rstrip()) == {fence_char}
            ):
                in_fence = False
            continue

        if line.strip() == "":
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
        else:
            blank_run = 0
            collapsed.append(line)

    final_text = "\n".join(collapsed).strip()
    return (final_text + "\n") if final_text else ""


def _detect_code_language(el: Tag | None) -> str:
    if el is None:
        return ""
    candidates: list[str] = []
    for node in (el, el.parent if isinstance(el.parent, Tag) else None, el.find("code")):
        if not isinstance(node, Tag):
            continue
        for attr in ("data-lang", "data-language"):
            val = node.get(attr)
            if isinstance(val, str) and val.strip():
                candidates.append(val.strip())
        classes = node.get("class") or []
        if isinstance(classes, list):
            for cls in classes:
                m = _LANG_CLASS_RE.search(cls)
                if m:
                    candidates.append(m.group(1))
                elif cls.lower() in {
                    "python", "javascript", "typescript", "rust", "go", "c", "cpp",
                    "java", "bash", "sql", "html", "css", "json", "yaml", "toml", "xml",
                }:
                    candidates.append(cls)
    for raw in candidates:
        low = raw.lower().strip("-_")
        mapped = _LANG_ALIASES.get(low, low)
        if mapped and re.match(r"^[a-zA-Z0-9+#._-]{1,20}$", mapped):
            return mapped
    return ""


class _CleanMarkdownConverter(MarkdownConverter):
    """Custom markdownify converter with fenced code language detection."""

    def convert_pre(self, el: Tag, text: str, parent_tags=None, **kwargs) -> str:  # type: ignore[override]
        lang = _detect_code_language(el)
        code_el = el.find("code")
        raw_code = code_el.get_text() if code_el else el.get_text()
        raw_code = raw_code.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
        if not raw_code.strip():
            return ""
        # Pick fence length longer than any backtick run inside the snippet
        longest = max((len(m.group(0)) for m in re.finditer(r"`+", raw_code)), default=0)
        fence = "`" * max(3, longest + 1)
        return f"\n\n{fence}{lang}\n{raw_code}\n{fence}\n\n"

    def convert_a(self, el: Tag, text: str, parent_tags=None, **kwargs) -> str:  # type: ignore[override]
        href = (el.get("href") or "").strip()
        if href.lower().startswith("javascript:"):
            return text
        if not text.strip():
            return ""
        if not href or href.startswith("#"):
            return text
        return f"[{text.strip()}]({href})"


def _select_main_node(soup: BeautifulSoup) -> Tag:
    """Pick the most likely primary-content element from an HTML page."""
    selectors = (
        "main",
        "article",
        "[role='main']",
        ".markdown-body",
        ".document .body",
        "div.body",
        ".wy-nav-content .rst-content",
        ".md-content__inner",
        "#content",
        ".content",
        "#main",
        ".main",
    )
    for sel in selectors:
        node = soup.select_one(sel)
        if node and len(node.get_text(" ", strip=True)) >= 120:
            return node
    return soup.body if soup.body else soup


def _absolutize_links(root: Tag, base_url: str) -> None:
    parsed_base = urlparse(base_url)
    if parsed_base.scheme not in ("http", "https"):
        return
    for a in root.find_all("a", href=True):
        href = a["href"].strip()
        if not href or href.startswith(("#", "mailto:", "javascript:", "http://", "https://")):
            continue
        a["href"] = urljoin(base_url, href)


def html_to_clean_markdown(
    html: str,
    *,
    base_url: str | None = None,
    select_main: bool = True,
) -> tuple[str, str, str]:
    """Convert HTML to clean Markdown.

    Returns (markdown_text, extracted_title, extracted_author).
    """
    soup = BeautifulSoup(html, "lxml")

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    og_title = soup.find("meta", attrs={"property": "og:title"})
    if og_title and og_title.get("content") and not title:
        title = str(og_title["content"]).strip()

    author = ""
    author_meta = soup.find("meta", attrs={"name": re.compile(r"^author$", re.I)})
    if author_meta and author_meta.get("content"):
        author = str(author_meta["content"]).strip()

    # Strip non-content executable/UI tags globally first
    for tag_name in _BOILERPLATE_TAGS:
        for t in soup.find_all(tag_name):
            t.decompose()

    target = _select_main_node(soup) if select_main else (soup.body or soup)

    # Remove nav/boilerplate inside the selected node
    for sel in _BOILERPLATE_SELECTORS:
        for t in target.select(sel):
            t.decompose()

    # Remove pilcrow permalink anchors common in Python/Sphinx/Rust docs
    for a in target.find_all("a"):
        if a.get_text(strip=True) in ("¶", "§", "#") and len(a.find_all()) == 0:
            a.decompose()

    if base_url:
        _absolutize_links(target, base_url)

    # If title wasn't in <title>, check first h1
    if not title:
        h1 = target.find("h1")
        if h1:
            title = h1.get_text(" ", strip=True)

    converter = _CleanMarkdownConverter(
        heading_style="ATX",
        bullets="-",
        strip=["img"],
        escape_asterisks=False,
        escape_underscores=False,
    )
    raw_md = converter.convert_soup(target)
    return clean_markdown(raw_md), title, author
