"""Safe URL fetcher supporting direct docs, HTML pages, GitHub blobs, and bounded crawls."""

from __future__ import annotations

import ipaddress
import mimetypes
import re
import socket
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urldefrag, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from .converter import SUPPORTED_EXTENSIONS
from .markdown_clean import clean_markdown, decode_bytes_safe, html_to_clean_markdown, slugify

_CONTENT_TYPE_EXT = {
    "application/pdf": ".pdf",
    "application/epub+zip": ".epub",
    "application/x-mobipocket-ebook": ".mobi",
    "application/vnd.amazon.ebook": ".azw3",
    "application/msword": ".doc",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "application/rtf": ".rtf",
    "text/rtf": ".rtf",
    "application/vnd.oasis.opendocument.text": ".odt",
    "text/markdown": ".md",
    "text/x-markdown": ".md",
    "text/x-rst": ".rst",
    "text/plain": ".txt",
    "text/html": ".html",
    "application/xhtml+xml": ".xhtml",
}

_SKIP_EXTENSIONS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".bmp",
    ".css", ".js", ".mjs", ".woff", ".woff2", ".ttf", ".eot",
    ".mp3", ".mp4", ".wav", ".avi", ".mov", ".webm",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".exe", ".dmg", ".msi",
    ".json", ".xml", ".rss", ".atom",
}


@dataclass
class FetchedArtifact:
    url: str
    final_url: str
    filename: str
    extension: str
    content_type: str
    local_path: Path | None = None
    markdown: str = ""
    title: str = ""
    author: str = ""
    pages_fetched: int = 1


def normalize_github_url(url: str) -> str:
    """Convert GitHub blob URLs to raw.githubusercontent.com for clean direct download."""
    parsed = urlparse(url)
    if parsed.netloc.lower() == "github.com":
        parts = parsed.path.strip("/").split("/")
        if len(parts) >= 5 and parts[2] == "blob":
            owner, repo, _, ref = parts[:4]
            rest = "/".join(parts[4:])
            return f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{rest}"
    return url


def validate_public_url(url: str, *, allow_private: bool = False) -> str:
    """Validate URL scheme and guard against SSRF to loopback/private/link-local hosts."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Only http:// and https:// URLs are allowed (got '{parsed.scheme or 'none'}').")
    if not parsed.hostname:
        raise ValueError("URL must include a valid hostname.")

    if allow_private:
        return url.strip()

    host = parsed.hostname.lower()
    if host in ("localhost", "localhost.localdomain") or host.endswith(".localhost"):
        raise ValueError("Refusing to fetch loopback/localhost URLs.")

    # Resolve IP literals and DNS records
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            raise ValueError(f"Refusing to fetch non-public IP address: {ip}")
    except ValueError as exc:
        if "Refusing" in str(exc):
            raise
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
            for info in infos:
                addr = ipaddress.ip_address(info[4][0])
                if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_reserved:
                    raise ValueError(f"Refusing to fetch host resolving to non-public IP: {addr}")
        except socket.gaierror:
            # Let requests raise a clear network/DNS error later
            pass

    return url.strip()


def _parse_content_disposition_filename(header: str) -> str:
    if not header:
        return ""
    m = re.search(r'filename\*=UTF-8\'\'([^;]+)', header, re.IGNORECASE)
    if m:
        return unquote(m.group(1).strip().strip('"'))
    m = re.search(r'filename="?([^";]+)"?', header, re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return ""


def _infer_extension(url: str, content_type: str, disposition_name: str) -> str:
    ct_base = (content_type or "").split(";", 1)[0].strip().lower()
    if ct_base in _CONTENT_TYPE_EXT and ct_base not in ("text/plain", "text/html"):
        return _CONTENT_TYPE_EXT[ct_base]

    for candidate in (disposition_name, urlparse(url).path):
        suffix = Path(unquote(candidate)).suffix.lower()
        if suffix in SUPPORTED_EXTENSIONS:
            return suffix

    if ct_base in _CONTENT_TYPE_EXT:
        return _CONTENT_TYPE_EXT[ct_base]

    guessed = mimetypes.guess_extension(ct_base) if ct_base else None
    if guessed and guessed.lower() in SUPPORTED_EXTENSIONS:
        return guessed.lower()

    return ".html"


def _make_session(user_agent: str) -> requests.Session:
    session = requests.Session()
    session.headers.update({
        "User-Agent": user_agent,
        "Accept": "text/html,application/xhtml+xml,application/pdf,application/epub+zip,text/markdown,text/plain;q=0.9,*/*;q=0.8",
    })
    return session


def _request_with_retries(
    session: requests.Session,
    url: str,
    *,
    timeout: int,
    max_retries: int,
    stream: bool = True,
) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(max(1, max_retries)):
        try:
            resp = session.get(url, timeout=timeout, stream=stream, allow_redirects=True)
            if resp.status_code in (429, 502, 503, 504) and attempt + 1 < max_retries:
                resp.close()
                time.sleep(1.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                time.sleep(1.0 * (attempt + 1))
                continue
            raise
    assert last_exc is not None
    raise last_exc


def check_url_status(url: str, *, timeout: int = 15, user_agent: str = "LocalRAGLibrary/1.0") -> dict:
    """Lightweight reachability check (HEAD with GET fallback) without downloading full files."""
    normalized = normalize_github_url(url)
    validate_public_url(normalized)
    session = _make_session(user_agent)
    try:
        resp = session.head(normalized, timeout=timeout, allow_redirects=True)
        if resp.status_code in (403, 405, 400):
            resp.close()
            resp = session.get(normalized, timeout=timeout, stream=True, allow_redirects=True, headers={"Range": "bytes=0-1024"})
        result = {
            "url": url,
            "final_url": resp.url,
            "status_code": resp.status_code,
            "ok": 200 <= resp.status_code < 400,
            "content_type": resp.headers.get("Content-Type", ""),
            "content_length": resp.headers.get("Content-Length", ""),
        }
        resp.close()
        return result
    except Exception as exc:
        return {"url": url, "ok": False, "status_code": 0, "error": str(exc)}


def fetch_url(
    url: str,
    dest_dir: Path,
    *,
    suggested_name: str | None = None,
    timeout: int = 60,
    max_download_mb: int = 250,
    max_retries: int = 3,
    user_agent: str = "LocalRAGLibrary/1.0 (+personal local knowledge base)",
) -> FetchedArtifact:
    """Download a single URL to dest_dir safely and return metadata."""
    normalized = normalize_github_url(url)
    validate_public_url(normalized)
    dest_dir.mkdir(parents=True, exist_ok=True)

    session = _make_session(user_agent)
    resp = _request_with_retries(session, normalized, timeout=timeout, max_retries=max_retries, stream=True)
    try:
        # Validate final URL after redirects too
        validate_public_url(resp.url)
        ct = resp.headers.get("Content-Type", "")
        disp = _parse_content_disposition_filename(resp.headers.get("Content-Disposition", ""))
        ext = _infer_extension(resp.url, ct, disp)
        max_bytes = max_download_mb * 1024 * 1024

        base_name = suggested_name or (Path(disp).stem if disp else "") or Path(urlparse(resp.url).path).stem or "page"
        filename = f"{slugify(base_name)}{ext}"
        target = dest_dir / filename

        total = 0
        with open(target, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                total += len(chunk)
                if total > max_bytes:
                    f.close()
                    target.unlink(missing_ok=True)
                    raise ValueError(f"Download exceeded size limit ({max_download_mb} MB): {url}")
                f.write(chunk)

        return FetchedArtifact(
            url=url,
            final_url=resp.url,
            filename=filename,
            extension=ext,
            content_type=ct,
            local_path=target,
            pages_fetched=1,
        )
    finally:
        resp.close()


def fetch_crawl_to_markdown(
    start_url: str,
    *,
    allowed_prefix: str = "",
    max_pages: int = 40,
    delay_seconds: float = 0.4,
    timeout: int = 45,
    max_retries: int = 2,
    user_agent: str = "LocalRAGLibrary/1.0 (+personal local knowledge base)",
    progress_cb=None,
) -> FetchedArtifact:
    """Politely crawl an HTML docs site within allowed_prefix and compile clean Markdown."""
    start_clean, _ = urldefrag(start_url.strip())
    validate_public_url(start_clean)
    parsed_start = urlparse(start_clean)
    prefix = allowed_prefix.strip() or start_clean.rsplit("/", 1)[0] + "/"
    if not prefix.startswith(("http://", "https://")):
        prefix = urljoin(start_clean, prefix)

    session = _make_session(user_agent)
    queue: deque[str] = deque([start_clean])
    visited: set[str] = set()
    sections: list[str] = []
    root_title = ""
    root_author = ""

    while queue and len(visited) < max_pages:
        cur = queue.popleft()
        if cur in visited:
            continue
        parsed_cur = urlparse(cur)
        if parsed_cur.netloc.lower() != parsed_start.netloc.lower():
            continue
        if not cur.startswith(prefix):
            continue
        suffix = Path(parsed_cur.path).suffix.lower()
        if suffix in _SKIP_EXTENSIONS:
            continue

        visited.add(cur)
        if progress_cb:
            progress_cb(f"Crawling ({len(visited)}/{max_pages}): {cur}")

        try:
            resp = _request_with_retries(session, cur, timeout=timeout, max_retries=max_retries, stream=False)
        except Exception:
            continue

        try:
            validate_public_url(resp.url)
            ct = (resp.headers.get("Content-Type") or "").lower()
            if "html" not in ct and "xhtml" not in ct:
                continue
            html = decode_bytes_safe(resp.content)
            md, page_title, page_author = html_to_clean_markdown(html, base_url=resp.url, select_main=True)
            if not root_title and page_title:
                root_title = page_title
            if not root_author and page_author:
                root_author = page_author

            if md.strip():
                header = f"<!-- source: {resp.url} -->"
                if page_title and not md.lstrip().startswith("# "):
                    sections.append(f"{header}\n\n## {page_title}\n\n{md.strip()}")
                else:
                    sections.append(f"{header}\n\n{md.strip()}")

            # Discover same-prefix links
            soup = BeautifulSoup(html, "lxml")
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                if not href or href.startswith(("mailto:", "javascript:", "tel:", "#")):
                    continue
                nxt, _ = urldefrag(urljoin(resp.url, href))
                # Drop query strings to avoid duplicate/faceted doc pages
                p_nxt = urlparse(nxt)
                nxt_clean = p_nxt._replace(query="").geturl()
                if nxt_clean not in visited and nxt_clean.startswith(prefix):
                    nxt_ext = Path(p_nxt.path).suffix.lower()
                    if nxt_ext not in _SKIP_EXTENSIONS and nxt_ext not in (".pdf", ".epub", ".mobi"):
                        queue.append(nxt_clean)
        finally:
            resp.close()

        if delay_seconds > 0 and queue and len(visited) < max_pages:
            time.sleep(delay_seconds)

    combined = clean_markdown("\n\n---\n\n".join(sections))
    if not combined.strip():
        raise RuntimeError(f"Crawl from {start_url} extracted no readable content.")
    return FetchedArtifact(
        url=start_url,
        final_url=start_clean,
        filename=f"{slugify(root_title or parsed_start.path)}.md",
        extension=".md",
        content_type="text/markdown",
        markdown=combined,
        title=root_title or parsed_start.netloc,
        author=root_author,
        pages_fetched=len(visited),
    )


def fetch_raw_list_to_markdown(
    urls: list[str],
    *,
    title: str,
    timeout: int = 45,
    max_retries: int = 2,
    delay_seconds: float = 0.25,
    user_agent: str = "LocalRAGLibrary/1.0 (+personal local knowledge base)",
    progress_cb=None,
) -> FetchedArtifact:
    """Fetch a curated list of Markdown/text/HTML URLs and combine cleanly."""
    session = _make_session(user_agent)
    sections: list[str] = []
    fetched = 0

    for idx, raw_url in enumerate(urls, start=1):
        norm = normalize_github_url(raw_url)
        validate_public_url(norm)
        if progress_cb:
            progress_cb(f"Fetching ({idx}/{len(urls)}): {norm}")
        try:
            resp = _request_with_retries(session, norm, timeout=timeout, max_retries=max_retries, stream=False)
        except Exception:
            continue
        try:
            ct = (resp.headers.get("Content-Type") or "").lower()
            if "html" in ct or norm.lower().endswith((".html", ".htm")):
                md, page_title, _ = html_to_clean_markdown(decode_bytes_safe(resp.content), base_url=resp.url)
                if md.strip():
                    label = page_title or Path(urlparse(norm).path).stem
                    body = md.strip() if md.lstrip().startswith("# ") else f"## {label}\n\n{md.strip()}"
                    sections.append(f"<!-- source: {resp.url} -->\n\n{body}")
                    fetched += 1
            else:
                text = decode_bytes_safe(resp.content).strip()
                if text:
                    sections.append(f"<!-- source: {resp.url} -->\n\n{text}")
                    fetched += 1
        finally:
            resp.close()
        if delay_seconds > 0 and idx < len(urls):
            time.sleep(delay_seconds)

    combined = clean_markdown("\n\n---\n\n".join(sections))
    if not combined.strip():
        raise RuntimeError(f"Could not fetch any content from {len(urls)} URLs for '{title}'.")
    return FetchedArtifact(
        url=urls[0],
        final_url=urls[0],
        filename=f"{slugify(title)}.md",
        extension=".md",
        content_type="text/markdown",
        markdown=combined,
        title=title,
        pages_fetched=fetched,
    )
