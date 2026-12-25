"""End-to-end automated tests for conversion, cleaning, chunking, hybrid RAG, and FastAPI."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import numpy as np
import pytest

from raglib.catalog import load_catalog
from raglib.chunker import chunk_markdown
from raglib.config import load_config
from raglib.converter import convert_file, find_calibre
from raglib.fetcher import normalize_github_url, validate_public_url
from raglib.markdown_clean import clean_markdown, html_to_clean_markdown, slugify
from raglib.pipeline import ingest_local_file, reindex_from_markdown
from raglib.store import RAGStore, build_context_packet, sanitize_fts_query

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DeterministicEmbedder:
    """Offline fake embedder so hybrid vector + RRF tests run instantaneously without downloads."""

    name = "fake"
    model_name = "fake:unit-test-v1"

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vocab = ("rust", "ownership", "borrow", "python", "generator", "yield", "http", "cache", "tcp", "socket")
        rows = []
        for t in texts:
            low = t.lower()
            vec = np.array([low.count(w) + 0.01 for w in vocab], dtype=np.float32)
            vec /= np.linalg.norm(vec)
            rows.append(vec)
        return np.vstack(rows)


def _make_cfg(tmp_path: Path):
    cfg = load_config(root=REPO_ROOT)
    data_dir = tmp_path / "data"
    cfg.paths.data_dir = data_dir
    cfg.paths.raw_dir = data_dir / "raw"
    cfg.paths.markdown_dir = data_dir / "markdown"
    cfg.paths.staging_dir = data_dir / "staging"
    cfg.paths.manifest_path = data_dir / "manifest.json"
    cfg.paths.db_path = data_dir / "rag.sqlite"
    cfg.embeddings.provider = "none"
    cfg.paths.ensure_dirs()
    return cfg


def test_slugify_and_windows_reserved():
    assert slugify("CON") == "con-doc"
    assert slugify("The Rust Book: v1.80!") == "the-rust-book-v1-80"


def test_clean_markdown_preserves_code_blocks_and_dehyphenates_pdf():
    raw = (
        "# Chapter 1\n\n"
        "This algo-\n"
        "rithm is fast and re-\n"
        "liable.\n\n"
        "42\n\n"
        "```python\n"
        "x = foo-\n"
        "bar\n"
        "```\n"
    )
    cleaned = clean_markdown(raw, is_pdf=True, strip_pagination=True)
    assert "algorithm is fast and reliable." in cleaned
    assert "\n42\n" not in cleaned
    # Code block must stay untouched verbatim
    assert "x = foo-\nbar" in cleaned


def test_html_to_clean_markdown_strips_nav_and_keeps_code_lang():
    html = """
    <html><head><title>Async Guide</title></head>
    <body>
      <nav><a href="/home">Home</a> Menu noise</nav>
      <main>
        <h1>Async Functions¶</h1>
        <p>Use promises cleanly in modern JS.</p>
        <pre><code class="language-javascript">async function fetchData(url) {
  return await fetch(url);
}</code></pre>
      </main>
      <footer>Copyright 2026</footer>
    </body></html>
    """
    md, title, _ = html_to_clean_markdown(html, base_url="https://example.org/docs/async")
    assert title == "Async Guide"
    assert "Menu noise" not in md
    assert "Copyright 2026" not in md
    assert "```javascript" in md
    assert "async function fetchData" in md


def test_chunk_markdown_respects_headings_and_code_fences():
    md = (
        "# Ownership\n\n"
        "Each value in Rust has an owner. " * 25 + "\n\n"
        "## Borrowing\n\n"
        "References allow you to borrow a value without taking ownership.\n\n"
        "```rust\n"
        "fn len(s: &String) -> usize {\n    s.len()\n}\n"
        "```\n"
    )
    chunks = chunk_markdown("rust-test", md, title="Rust Guide", target_tokens=150, max_tokens=260, min_tokens=40)
    assert len(chunks) >= 2
    assert any("Borrowing" in c.heading for c in chunks)
    # Code fence should remain paired inside its chunk
    code_chunks = [c for c in chunks if "fn len(s: &String)" in c.content]
    assert len(code_chunks) == 1
    assert code_chunks[0].content.count("```") == 2


def test_convert_pdf_docx_epub_rst_html_txt(tmp_path: Path):
    # 1. Plain text & RST
    rst = tmp_path / "sample.rst"
    rst.write_text("My Guide\n========\n\nIntro ``code()`` text.\n\n.. code-block:: python\n\n   print('hi')\n", encoding="utf-8")
    r_rst = convert_file(rst)
    assert "# My Guide" in r_rst.markdown
    assert "`code()`" in r_rst.markdown
    assert "```python" in r_rst.markdown

    # 2. PDF (generated via PyMuPDF)
    import pymupdf as fitz

    pdf = tmp_path / "manual.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 80), "Network Sockets", fontsize=20)
    page.insert_text((72, 120), "TCP provides reliable ordered byte streams over IP networks.", fontsize=11)
    page.insert_text((72, 150), "socket.connect(('example.org', 443))", fontsize=10, fontname="cour")
    doc.save(str(pdf))
    doc.close()
    r_pdf = convert_file(pdf)
    assert "Network Sockets" in r_pdf.markdown
    assert "reliable ordered byte streams" in r_pdf.markdown
    assert "```" in r_pdf.markdown

    # 3. DOCX (generated via python-docx)
    from docx import Document

    docx_path = tmp_path / "notes.docx"
    wd = Document()
    wd.add_heading("HTTP Caching", level=1)
    wd.add_paragraph("Cache-Control headers control freshness lifetimes.")
    tbl = wd.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Directive"
    tbl.cell(0, 1).text = "Meaning"
    tbl.cell(1, 0).text = "max-age"
    tbl.cell(1, 1).text = "Fresh seconds"
    wd.save(str(docx_path))
    r_docx = convert_file(docx_path)
    assert "# HTTP Caching" in r_docx.markdown
    assert "| Directive | Meaning |" in r_docx.markdown

    # 4. EPUB (generated via EbookLib)
    from ebooklib import epub

    epub_path = tmp_path / "book.epub"
    book = epub.EpubBook()
    book.set_identifier("id123")
    book.set_title("Generators Handbook")
    book.set_language("en")
    book.add_author("Jane Doe")
    ch = epub.EpubHtml(title="Yield", file_name="ch1.xhtml", lang="en")
    ch.content = "<html><body><h1>Python Generators</h1><p>Use yield to produce values lazily.</p></body></html>"
    book.add_item(ch)
    book.spine = ["nav", ch]
    book.add_item(epub.EpubNcx())
    book.add_item(epub.EpubNav())
    epub.write_epub(str(epub_path), book)
    r_epub = convert_file(epub_path)
    assert r_epub.title == "Generators Handbook"
    assert "yield" in r_epub.markdown


def test_url_normalization_and_ssrf_guard():
    assert (
        normalize_github_url("https://github.com/org/repo/blob/main/docs/intro.md")
        == "https://raw.githubusercontent.com/org/repo/main/docs/intro.md"
    )
    with pytest.raises(ValueError):
        validate_public_url("http://127.0.0.1:8080/secret")
    with pytest.raises(ValueError):
        validate_public_url("http://localhost/admin")
    with pytest.raises(ValueError):
        validate_public_url("file:///etc/passwd")


def test_ingest_hybrid_search_context_budget_and_reindex(tmp_path: Path):
    cfg = _make_cfg(tmp_path)
    store = RAGStore(cfg)
    embedder = _DeterministicEmbedder()

    md1 = tmp_path / "rust.md"
    md1.write_text("# Rust Ownership\n\nBorrowing uses references (&T) and enforces lifetimes without garbage collection.\n", encoding="utf-8")
    md2 = tmp_path / "python.md"
    md2.write_text("# Python Generators\n\nA generator function uses the yield keyword to emit items lazily.\n", encoding="utf-8")

    ingest_local_file(cfg, store, md1, category="programming-languages", provider=embedder)
    ingest_local_file(cfg, store, md2, category="programming-languages", provider=embedder)

    assert cfg.paths.manifest_path.exists()
    assert store.stats()["document_count"] == 2
    assert store.stats()["embedded_chunk_count"] == 2

    # Ensure code symbols don't crash FTS5
    assert sanitize_fts_query("std::vector<int> C++ &T")

    hits = store.search_hybrid("rust borrow references (&T)", top_k=3, mode="hybrid", embedding_provider=embedder)
    assert hits and hits[0].title == "Rust Ownership"
    assert hits[0].bm25_rank == 1
    assert hits[0].vector_rank == 1

    packet = build_context_packet(hits, token_budget=250)
    assert packet["tokens_used"] <= 250
    assert "[1] Rust Ownership" in packet["context_text"]

    # Reindex from canonical Markdown on disk
    store.delete_document(hits[0].doc_id, delete_files=False)
    assert store.stats()["document_count"] == 1
    res = reindex_from_markdown(cfg, store, with_embeddings=False)
    assert res["indexed"] == 2
    assert store.stats()["document_count"] == 2


def test_catalog_loads_all_four_categories():
    cfg = load_config(root=REPO_ROOT)
    sources = load_catalog(cfg.paths.catalog_path)
    cats = {s.category for s in sources}
    assert {
        "programming-languages",
        "cs-math-textbooks",
        "systems-cli-networking",
        "web-standards-docs",
    }.issubset(cats)
    assert len(sources) >= 30


def test_fastapi_endpoints_smoke(tmp_path: Path):
    from fastapi.testclient import TestClient

    os.environ["LIBRARY_ROOT"] = str(REPO_ROOT)
    os.environ["LIBRARY_DATA_DIR"] = str(tmp_path / "api_data")
    import importlib
    import server.app as server_app

    importlib.reload(server_app)
    client = TestClient(server_app.app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["ok"] is True

    r_cat = client.get("/api/catalog")
    assert r_cat.status_code == 200
    assert len(r_cat.json()["items"]) >= 30

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Local RAG Library" in r_home.text
    assert find_calibre() is None or Path(find_calibre()).exists()


def test_nano_bridge_loopback_and_streaming(tmp_path: Path):
    import asyncio
    import json
    import socket
    import threading
    import time

    import httpx
    import uvicorn
    import websockets
    from fastapi.testclient import TestClient

    os.environ["LIBRARY_ROOT"] = str(REPO_ROOT)
    os.environ["LIBRARY_DATA_DIR"] = str(tmp_path / "bridge_data")
    import importlib
    import server.app as server_app

    importlib.reload(server_app)
    client = TestClient(server_app.app)

    # Worker page served
    assert client.get("/worker").status_code == 200

    # Without connected worker, /api/nano/chat fails cleanly with 503
    r_offline = client.post("/api/nano/chat", json={"prompt": "hi"})
    assert r_offline.status_code == 503

    # Proxied/Tailscale-forwarded worker connection MUST be rejected
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/nano-worker", headers={"x-forwarded-for": "100.65.124.0"}) as ws:
            ws.receive_text()

    # Run a real single-loop uvicorn instance on a free localhost port to verify real WS + NDJSON streaming
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(server_app.app, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(config)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()

    try:
        base = f"http://127.0.0.1:{port}"
        for _ in range(50):
            try:
                if httpx.get(f"{base}/api/health", timeout=0.5).status_code == 200:
                    break
            except Exception:
                time.sleep(0.05)

        async def run_flow():
            ws_url = f"ws://127.0.0.1:{port}/ws/nano-worker"
            async with websockets.connect(ws_url) as ws:
                await ws.send(json.dumps({"type": "status", "availability": "available", "input_quota": 4096}))
                await asyncio.sleep(0.05)

                async with httpx.AsyncClient(timeout=10.0) as ac:
                    st = (await ac.get(f"{base}/api/nano/status")).json()
                    assert st["connected"] is True
                    assert st["availability"] == "available"
                    assert st["input_quota"] == 4096

                    async def mock_worker():
                        msg = json.loads(await ws.recv())
                        rid = msg["request_id"]
                        assert msg["prompt"] == "What is Rust?"
                        await ws.send(json.dumps({"type": "meta", "request_id": rid, "input_usage": 120, "input_quota": 4096}))
                        await ws.send(json.dumps({"type": "delta", "request_id": rid, "text": "Hello "}))
                        await ws.send(json.dumps({"type": "delta", "request_id": rid, "text": "from Nano [1]."}))
                        await ws.send(json.dumps({"type": "done", "request_id": rid}))

                    worker_task = asyncio.create_task(mock_worker())
                    resp = await ac.post(f"{base}/api/nano/chat", json={"system_prompt": "sys", "prompt": "What is Rust?"})
                    await worker_task
                    assert resp.status_code == 200
                    events = [json.loads(line) for line in resp.text.strip().splitlines()]
                    assert events[0]["type"] == "meta"
                    assert "".join(e["text"] for e in events if e["type"] == "delta") == "Hello from Nano [1]."
                    assert events[-1]["type"] == "done"

                    # Reset command reaches worker
                    assert (await ac.post(f"{base}/api/nano/reset")).json()["ok"] is True
                    reset_msg = json.loads(await ws.recv())
                    assert reset_msg["type"] == "reset"

        asyncio.run(run_flow())
    finally:
        srv.should_exit = True
        t.join(timeout=5)


def test_shared_tools_and_cloud_exclusions(tmp_path: Path):
    from raglib.tools import (
        tool_library_stats,
        tool_list_documents,
        tool_read_document_chunks,
        tool_search_library,
    )

    cfg = _make_cfg(tmp_path)
    store = RAGStore(cfg)

    pub_md = tmp_path / "pub.md"
    pub_md.write_text("# Go Channels\n\nChannels connect concurrent goroutines safely.\n", encoding="utf-8")
    priv_md = tmp_path / "priv.md"
    priv_md.write_text("# Private Secret\n\nPersonal goroutine project secret token XYZ.\n", encoding="utf-8")

    pub_doc = ingest_local_file(cfg, store, pub_md, category="programming-languages")["doc"]
    priv_doc = ingest_local_file(cfg, store, priv_md, category="custom")["doc"]

    # Without exclusion, both appear
    assert tool_list_documents(store)["total"] == 2
    assert tool_library_stats(store, cfg)["document_count"] == 2

    # With cloud exclusion=["custom"], custom doc is completely hidden across every tool
    excl = ["custom"]
    listed = tool_list_documents(store, exclude_categories=excl)
    assert listed["total"] == 1
    assert listed["documents"][0]["doc_id"] == pub_doc["doc_id"]

    st = tool_library_stats(store, cfg, exclude_categories=excl)
    assert st["document_count"] == 1

    srch = tool_search_library(store, cfg, query="goroutine", mode="bm25", exclude_categories=excl)
    assert "Private Secret" not in srch["context_text"]
    assert "Go Channels" in srch["context_text"]

    blocked = tool_read_document_chunks(store, cfg, doc_id=priv_doc["doc_id"], exclude_categories=excl)
    assert "error" in blocked

    allowed = tool_read_document_chunks(store, cfg, doc_id=pub_doc["doc_id"], start_chunk=0, count=99, exclude_categories=excl)
    assert allowed["returned_chunks"] == 1


def test_mcp_streamable_http_and_bearer_auth(tmp_path: Path):
    import asyncio
    import importlib
    import json
    import socket
    import threading
    import time

    import httpx
    import uvicorn
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    os.environ["LIBRARY_ROOT"] = str(REPO_ROOT)
    os.environ["LIBRARY_DATA_DIR"] = str(tmp_path / "mcp_data")
    os.environ["MCP_BEARER_TOKEN"] = "unit-test-token-42"
    os.environ["MCP_ALLOWED_HOSTS"] = "127.0.0.1,127.0.0.1:*,localhost,localhost:*,my-host.example.ts.net"
    try:
        import server.app as server_app

        importlib.reload(server_app)

        md = tmp_path / "http_doc.md"
        md.write_text("# SQLite WAL\n\nWrite-Ahead Logging allows concurrent readers alongside one writer.\n", encoding="utf-8")
        ingest_local_file(server_app.cfg, server_app.store, md, category="systems-cli-networking")

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        srv = uvicorn.Server(uvicorn.Config(server_app.app, host="127.0.0.1", port=port, log_level="error"))
        t = threading.Thread(target=srv.run, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            for _ in range(50):
                try:
                    if httpx.get(f"{base}/api/health", timeout=0.5).status_code == 200:
                        break
                except Exception:
                    time.sleep(0.05)

            # 1. Missing token -> 401
            r_unauth = httpx.post(f"{base}/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
            assert r_unauth.status_code == 401

            # 2. Disallowed Host header -> 421 (DNS-rebinding protection active)
            r_badhost = httpx.post(
                f"{base}/mcp",
                headers={"Authorization": "Bearer unit-test-token-42", "Host": "evil.example.com", "Accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": "initialize"},
            )
            assert r_badhost.status_code == 421

            # 3. Valid Tailscale Host + Bearer token through official mcp 2.x client
            async def run_mcp():
                import httpx2

                async with httpx2.AsyncClient(
                    headers={
                        "Authorization": "Bearer unit-test-token-42",
                        "Host": "my-host.example.ts.net",
                    },
                    timeout=15.0,
                ) as hc:
                    async with streamable_http_client(f"{base}/mcp", http_client=hc) as (r_stream, w_stream):
                        async with ClientSession(r_stream, w_stream) as session:
                            await session.initialize()
                            tools_res = await session.list_tools()
                            names = {tool.name for tool in tools_res.tools}
                            assert {
                                "search_library",
                                "list_documents",
                                "read_document_chunks",
                                "list_catalog",
                                "library_stats",
                            }.issubset(names)

                            res = await session.call_tool("search_library", {"query": "Write-Ahead Logging", "mode": "bm25"})
                            payload = json.loads(res.content[0].text)
                            assert "SQLite WAL" in payload["context_text"]

            asyncio.run(run_mcp())
        finally:
            srv.should_exit = True
            t.join(timeout=5)
    finally:
        os.environ.pop("MCP_BEARER_TOKEN", None)
        os.environ.pop("MCP_ALLOWED_HOSTS", None)


def test_gemini_agent_tool_loop_and_cap(tmp_path: Path):
    from types import SimpleNamespace
    from server.gemini_agent import run_gemini_tool_loop

    cfg = _make_cfg(tmp_path)
    cfg.gemini_api.max_tool_calls = 2
    cfg.gemini_api.cloud_exclude_categories = ["custom"]
    store = RAGStore(cfg)

    md = tmp_path / "rust_life.md"
    md.write_text("# Lifetimes\n\nLifetimes ensure references are valid as long as needed.\n", encoding="utf-8")
    ingest_local_file(cfg, store, md, category="programming-languages")

    class _FakeModels:
        def __init__(self):
            self.calls = 0

        def generate_content(self, model, contents, config):
            self.calls += 1
            # Keep requesting search_library until tools are removed (cap forced)
            if config.tools:
                fc = SimpleNamespace(name="search_library", args={"query": "lifetimes", "mode": "bm25"}, id=f"c{self.calls}")
                return SimpleNamespace(
                    function_calls=[fc],
                    text="",
                    candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
                )
            return SimpleNamespace(function_calls=[], text="Lifetimes keep references valid [1].", candidates=[])

    fake_client = SimpleNamespace(models=_FakeModels())
    events: list[dict] = []
    run_gemini_tool_loop(
        cfg=cfg,
        store=store,
        provider_getter=lambda: (None, "none"),
        prompt="Explain lifetimes",
        emit=events.append,
        client=fake_client,
    )
    tool_events = [e for e in events if e["type"] == "tool"]
    assert len(tool_events) == 2
    assert any(e["type"] == "delta" and "references valid" in e["text"] for e in events)
    done = [e for e in events if e["type"] == "done"][-1]
    assert done["tool_calls_used"] == 2
    assert done["tool_cap_reached"] is True
