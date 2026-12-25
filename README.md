# local-rag-mcp

I put this project together to keep my own collection of free, open-license textbooks, technical manuals, and programming language documentation stored locally and searchable with both traditional full-text search and small local LLMs—especially Chrome's built-in **Gemini Nano** (`LanguageModel`).

Everything I add gets converted into **clean canonical Markdown** with YAML frontmatter first, then chunked, indexed in a portable **SQLite** database (`FTS5` BM25 + local ONNX vector embeddings via `fastembed`), and served through a lightweight FastAPI web UI. I keep the server bound to localhost and access it from my phone over **Tailscale Serve**.

---

## How I Laid It Out

```text
local-rag-mcp\
├── config.yaml            # Portable defaults (paths, chunking, embeddings, MCP, Gemini API)
├── config.local.yaml      # Optional gitignored overrides (e.g. your real Tailscale hostname)
├── .env                   # Optional local secrets (GEMINI_API_KEY, MCP_BEARER_TOKEN) — gitignored
├── .env.example           # Template for .env
├── start.bat              # Launches the local FastAPI server on 127.0.0.1:8765
├── start-worker.bat       # Opens Chrome to /worker so my phone can use PC Gemini Nano
├── catalog\sources.yaml   # Curated list of 40 free/open-license sources across 4 categories
├── data\                  # Gitignored local archive
│   ├── raw\               # Original downloaded/uploaded files organized by category
│   ├── markdown\          # Clean canonical Markdown + YAML frontmatter (Obsidian/VS Code friendly)
│   ├── staging\           # Temporary conversion workspace (auto-cleaned)
│   ├── manifest.json      # Human-readable document registry synced with SQLite
│   └── rag.sqlite         # Portable SQLite DB (docs, chunks, FTS5 BM25, float32 vectors)
├── raglib\                # Converters, cleaner, fetcher, chunker, store, shared tools, MCP, CLI
├── server\                # FastAPI backend, Nano WebSocket bridge, Gemini API agent & web UI
└── tests\                 # Automated pytest suite (13 tests covering pipeline, bridge, MCP & Gemini)
```

I designed `catalog\sources.yaml` to be **catalog-only by default**—nothing downloads until I explicitly pull an item, a category, or everything.

---

## Quick Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
Copy-Item .env.example .env   # optional: only needed for Gemini API or MCP bearer auth
```

*(Optional)* For `.mobi`, `.azw3`, `.doc`, `.rtf`, `.odt`, `.lit`, and `.fb2` conversion, install **Calibre** (`ebook-convert` is auto-detected on Windows, macOS, and Linux, or set `converter.calibre_path` in `config.yaml`).

---

## Running It

1. **Start the server** (double-click `start.bat`, or run):
   ```powershell
   .\.venv\Scripts\python.exe -m raglib.cli serve
   ```
2. **Open the UI:**
   - On the host PC: **http://127.0.0.1:8765**
   - On my phone over Tailscale: **https://your-host.your-tailnet.ts.net**
3. **Optional — keep PC Gemini Nano available to my phone:**
   Double-click `start-worker.bat` (or open **http://127.0.0.1:8765/worker** in desktop Chrome on the host PC) and leave that tab open. If Chrome shows the model as downloadable, click **Prepare / Download Gemini Nano** once.

---

## Tailscale Setup I Use

I keep FastAPI safely bound to `127.0.0.1:8765` and let Tailscale handle private HTTPS (tailnet-only, no firewall rules, no public port):

```powershell
tailscale serve --bg 8765         # Proxy https://your-host.your-tailnet.ts.net -> http://127.0.0.1:8765
tailscale serve status            # Verify active proxy
tailscale serve --https=443 off   # Disable if I ever want to turn it off
```

To allow your real Tailscale hostname on the `/mcp` endpoint (DNS-rebinding protection), add a gitignored `config.local.yaml`:

```yaml
mcp:
  allowed_hosts:
    - "127.0.0.1"
    - "127.0.0.1:*"
    - "localhost"
    - "localhost:*"
    - "[::1]"
    - "[::1]:*"
    - "your-host.your-tailnet.ts.net"
    - "your-host.your-tailnet.ts.net:*"
```

*(Alternatively, set `MCP_ALLOWED_HOSTS` as a comma-separated environment variable.)*

I never use `tailscale funnel` for this app since the web UI has no login screen.

---

## How I Add & Manage Content

### From the Web UI
- **Catalog** — check URL reachability, pull a single book/manual, pull an entire category, or pull everything not yet indexed.
- **Add Source** — drag-and-drop local files (`.pdf`, `.epub`, `.mobi`, `.azw`, `.azw3`, `.doc`, `.docx`, `.rtf`, `.odt`, `.lit`, `.fb2`, `.html`, `.htm`, `.xhtml`, `.txt`, `.md`, `.markdown`, `.rst`) or paste a web URL / GitHub blob link / docs prefix to crawl. There's also a checkbox to save URLs into `catalog\sources.yaml`.
- **Library** — browse indexed docs, inspect the generated canonical Markdown, delete entries, or reindex everything straight from `data\markdown\`.

### From the CLI
```powershell
# Inspect and verify the catalog without downloading full books
.\.venv\Scripts\python.exe -m raglib.cli catalog list
.\.venv\Scripts\python.exe -m raglib.cli catalog check

# Pull catalog items (automatically skips anything already indexed unless --force)
.\.venv\Scripts\python.exe -m raglib.cli catalog pull rfc-8259-json rust-book
.\.venv\Scripts\python.exe -m raglib.cli catalog pull --category programming-languages
.\.venv\Scripts\python.exe -m raglib.cli catalog pull --all

# Bulk-ingest a whole folder recursively (loads fastembed once for the entire batch)
.\.venv\Scripts\python.exe -m raglib.cli ingest "D:\MyBooks" --category cs-math-textbooks --tags "batch1"

# Add a single web URL or crawl a documentation prefix
.\.venv\Scripts\python.exe -m raglib.cli add-url https://example.org/manual.pdf --category custom
.\.venv\Scripts\python.exe -m raglib.cli add-url https://docs.python.org/3/tutorial/index.html --mode crawl --max-pages 20 --prefix https://docs.python.org/3/tutorial/ --category programming-languages

# Convert a single file to clean Markdown without indexing it
.\.venv\Scripts\python.exe -m raglib.cli to-markdown input.mobi -o output.md

# Rebuild SQLite index directly from canonical Markdown
.\.venv\Scripts\python.exe -m raglib.cli reindex

# Search directly from PowerShell
.\.venv\Scripts\python.exe -m raglib.cli search "borrowing and lifetimes in Rust" -k 5
.\.venv\Scripts\python.exe -m raglib.cli search "WAL checkpoint" --mode bm25 -k 10

# Check library counts, embedding provider, and Calibre path
.\.venv\Scripts\python.exe -m raglib.cli stats
```

*(If I'm importing a massive folder that's already on disk, I can flip `converter.keep_raw: false` in `config.local.yaml` so I don't store duplicate raw copies under `data\raw\`.)*

---

## Conversion & Indexing Pipeline

- **PDF (`PyMuPDF`):** detects headings by font size, wraps monospace spans in fenced code blocks, de-hyphenates wrapped lines, strips repeated page headers/footers, and falls back to Calibre if a PDF is stubborn.
- **EPUB (`EbookLib` + `markdownify`):** walks the book spine in reading order and converts HTML to clean Markdown with fenced code language tags.
- **MOBI / AZW3 / DOC / RTF / ODT / LIT / FB2:** converted via **Calibre** (`ebook-convert`) into structured EPUB, then run through the same clean Markdown pipeline.
- **DOCX (`python-docx`):** preserves reading order across paragraphs, headings, code styles, lists, and Markdown tables.
- **HTML / RST / MD / TXT:** strips nav/footer/script boilerplate, normalizes Unicode and line endings, keeps code fences untouched, and writes YAML frontmatter with source URL, license, tags, and SHA-256 hash.
- **Chunking:** heading-aware, code-fence-safe, `tiktoken`-bounded chunks tuned for small context windows (`target_tokens: 400`, `max_tokens: 550`, `overlap_tokens: 60`) with breadcrumb headers so small models keep chapter context.
- **Search:** SQLite `FTS5` BM25 (`porter unicode61`) combined with `float32` cosine similarity vectors from `fastembed` (`BAAI/bge-small-en-v1.5`, ONNX on CPU—no PyTorch) via Reciprocal Rank Fusion (RRF). Falls back gracefully to local Ollama embeddings or pure BM25 if configured.

### Non-AI Search
If I just want fast keyword lookup without any LLM or embeddings:
- In the UI: set **Mode → `BM25 Keyword`** and **LLM → `Retrieval Only`**.
- On the CLI: pass `--mode bm25` to `raglib.cli search`.
- Because `data\markdown\` is plain Markdown, I can also open it directly in **Obsidian**, **VS Code**, or search it with **`ripgrep`**.

---

## LLM Options I Wired Into the UI

The **Ask & Search** dropdown supports five modes:

1. **Chrome Gemini Nano (this device)** — uses Chrome's built-in `LanguageModel` API directly in desktop Chrome with `inputQuota` checks and streaming. Requires a compatible desktop Chrome build (~22 GB free disk space on the Chrome profile volume, and either >4 GB VRAM or 16 GB+ RAM & 4+ CPU cores).
2. **PC Gemini Nano (via Bridge)** — my phone doesn't have built-in Gemini Nano, so I built a WebSocket bridge (`server\nano_bridge.py`) between FastAPI and a local Chrome tab at `http://127.0.0.1:8765/worker`. Worker registration is strictly locked to direct `127.0.0.1` (proxy/Tailscale-forwarded headers are rejected), while my phone streams prompts and responses over HTTPS through Tailscale. On devices without local Nano, the UI auto-selects this mode.
3. **Gemini Pro (API + Tools)** — uses the `google-genai` SDK with an explicit tool-calling loop over my read-only library tools (`max_tool_calls: 5` in `config.yaml`). Requires a Google AI Studio key in `.env` (`GEMINI_API_KEY`). By default I keep `cloud_exclude_categories: ["custom"]` in `config.yaml` so personal uploads aren't sent to Google's cloud API.
4. **Ollama Fallback** — proxies `/api/ollama/chat` to my local Ollama instance (`http://127.0.0.1:11434`, default `llama3.2:3b`).
5. **Retrieval Only** — shows ranked excerpts, scores, and a **Copy Prompt** button to paste anywhere.

---

## Exposing the Library as an MCP Tool Server

All MCP tools share one read-only layer (`raglib\tools.py`): `search_library`, `list_documents`, `read_document_chunks`, `list_catalog`, and `library_stats`. Every excerpt carries an untrusted-data notice to reduce prompt-injection risk from ingested PDFs/webpages.

- **Local `stdio`** (for local agents on the host PC):
  ```json
  {
    "command": "C:\\path\\to\\local-rag-mcp\\.venv\\Scripts\\python.exe",
    "args": ["-m", "raglib.mcp_server"]
  }
  ```
  When the server is already running, `stdio` proxies reads through `http://127.0.0.1:8765/api/tools/*` to reuse the single warm `fastembed` model in RAM; if the server is stopped, it falls back directly to SQLite + lazy `fastembed`.

- **Streamable HTTP (tailnet-only):**
  Mounted directly inside FastAPI at **`http://127.0.0.1:8765/mcp`** (and **`https://your-host.your-tailnet.ts.net/mcp`** via Tailscale Serve). Host allowlisting is enabled by default and Bearer auth can be turned on by setting `MCP_BEARER_TOKEN` in `.env`.

### Optional `.env`
```env
GEMINI_API_KEY=your-google-ai-studio-key
# Optional: require Authorization: Bearer <token> on /mcp and /api/tools/*
# MCP_BEARER_TOKEN=some-long-random-secret
```

Restart the server after changing `.env`, `config.yaml`, or `config.local.yaml`.

---

## Running My Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests\test_pipeline.py
```

Covers Markdown cleaning, PDF/EPUB/DOCX/RST/HTML/TXT conversion, chunking, SSRF guards, hybrid BM25 + vector RRF search, reindexing, the loopback-only Nano WebSocket bridge, cloud category exclusions, MCP Streamable HTTP (`401` / `421` / tool round-trip), and the Gemini API tool-call cap.

---

## License

Licensed under the **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)** — see [LICENSE](LICENSE).

Third-party books and documentation referenced in `catalog/sources.yaml` are not bundled in this repository and remain under their own respective licenses.
