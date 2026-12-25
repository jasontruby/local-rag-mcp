"""FastAPI backend: hybrid search, catalog manager, URL/file ingest, Markdown viewer, Ollama fallback."""

from __future__ import annotations

import hmac
import json as _json
import os
import shutil
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import requests
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile, WebSocket
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from raglib.mcp_server import build_mcp_http_app
from raglib.tools import (
    tool_library_stats,
    tool_list_catalog,
    tool_list_documents,
    tool_read_document_chunks,
    tool_search_library,
)

from .gemini_agent import gemini_api_status, stream_gemini_chat
from .nano_bridge import NanoBridge, is_loopback_direct

from raglib.catalog import CATEGORY_LABELS, get_catalog_with_status, load_catalog
from raglib.config import load_config
from raglib.converter import SUPPORTED_EXTENSIONS, find_calibre
from raglib.embeddings import get_embedding_provider, probe_embedding_status
from raglib.fetcher import check_url_status
from raglib.markdown_clean import slugify
from raglib.pipeline import (
    ingest_local_file,
    ingest_url,
    pull_catalog_batch,
    reindex_from_markdown,
)
from raglib.store import RAGStore, build_context_packet, utc_now_iso

cfg = load_config()
store = RAGStore(cfg)
STATIC_DIR = Path(__file__).resolve().parent / "static"


@dataclass
class JobState:
    job_id: str
    kind: str
    label: str
    status: str = "queued"  # queued | running | completed | failed
    created_at: str = ""
    finished_at: str = ""
    logs: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str = ""

    def log(self, msg: str) -> None:
        self.logs.append(f"[{utc_now_iso()[11:19]}] {msg}")
        if len(self.logs) > 250:
            self.logs = self.logs[-250:]


class JobManager:
    def __init__(self, max_workers: int = 2) -> None:
        self._jobs: dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers)

    def submit(self, kind: str, label: str, fn) -> JobState:
        jid = uuid.uuid4().hex[:12]
        job = JobState(job_id=jid, kind=kind, label=label, created_at=utc_now_iso())
        with self._lock:
            self._jobs[jid] = job
            # Trim old finished jobs beyond 50
            if len(self._jobs) > 50:
                oldest = sorted(self._jobs.values(), key=lambda j: j.created_at)
                for old in oldest[:-50]:
                    if old.status in ("completed", "failed"):
                        self._jobs.pop(old.job_id, None)

        def runner() -> None:
            with self._lock:
                job.status = "running"
            job.log(f"Started: {label}")
            try:
                res = fn(job.log)
                with self._lock:
                    job.result = res
                    job.status = "completed"
                    job.finished_at = utc_now_iso()
                job.log("Completed.")
            except Exception as exc:
                with self._lock:
                    job.error = str(exc)
                    job.status = "failed"
                    job.finished_at = utc_now_iso()
                job.log(f"FAILED: {exc}")

        self._pool.submit(runner)
        return job

    def list_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [asdict(j) for j in sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)]

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return asdict(j) if j else None


jobs = JobManager(max_workers=2)
nano_bridge = NanoBridge()
_embed_lock = threading.Lock()
_cached_provider = None
_cached_provider_status = ""


def _get_provider_cached():
    global _cached_provider, _cached_provider_status
    with _embed_lock:
        if _cached_provider is None and not _cached_provider_status:
            _cached_provider, _cached_provider_status = get_embedding_provider(cfg.embeddings)
        return _cached_provider, _cached_provider_status


def _reset_provider_cache() -> None:
    global _cached_provider, _cached_provider_status
    with _embed_lock:
        _cached_provider = None
        _cached_provider_status = ""


def _append_to_catalog_yaml(entry: dict[str, Any]) -> None:
    cfg.paths.catalog_path.parent.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"sources": []}
    if cfg.paths.catalog_path.exists():
        loaded = yaml.safe_load(cfg.paths.catalog_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            data = loaded
            data.setdefault("sources", [])
    existing_ids = {str(s.get("id")) for s in data["sources"] if isinstance(s, dict)}
    if entry["id"] in existing_ids:
        return
    data["sources"].append(entry)
    cfg.paths.catalog_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100),
        encoding="utf-8",
    )


def _ollama_models() -> dict[str, Any]:
    try:
        r = requests.get(f"{cfg.llm.ollama_url.rstrip('/')}/api/tags", timeout=1.5)
        if r.status_code != 200:
            return {"reachable": False, "models": []}
        models = [m.get("name", "") for m in r.json().get("models", []) if m.get("name")]
        return {"reachable": True, "models": models, "default_model": cfg.llm.ollama_default_model}
    except Exception:
        return {"reachable": False, "models": [], "default_model": cfg.llm.ollama_default_model}


# ---------------------------------------------------------------------------
# Request schemas
# ---------------------------------------------------------------------------

class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    category: str | None = None
    doc_ids: list[str] | None = None
    mode: str = Field(default="hybrid")  # hybrid | bm25 | vector
    token_budget: int = Field(default=2200, ge=256, le=16000)


class CatalogPullRequest(BaseModel):
    ids: list[str] | None = None
    category: str | None = None
    all: bool = False
    force: bool = False


class CatalogCheckRequest(BaseModel):
    ids: list[str] | None = None
    category: str | None = None


class UrlIngestRequest(BaseModel):
    url: str = Field(min_length=8)
    category: str = "custom"
    title: str = ""
    author: str = ""
    license: str = "web/check-source"
    tags: list[str] = Field(default_factory=list)
    mode: str = "auto"  # auto | direct | crawl
    max_pages: int = Field(default=25, ge=1, le=200)
    allowed_prefix: str = ""
    save_to_catalog: bool = False


class ReindexRequest(BaseModel):
    with_embeddings: bool = True


class OllamaChatRequest(BaseModel):
    model: str | None = None
    system_prompt: str = ""
    prompt: str = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class NanoChatRequest(BaseModel):
    system_prompt: str = ""
    prompt: str = Field(min_length=1)


class GeminiChatRequest(BaseModel):
    prompt: str = Field(min_length=1)
    model: str | None = None
    system_prompt: str = ""
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)


class ToolSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    category: str = ""
    top_k: int = Field(default=5, ge=1, le=15)
    mode: str = "hybrid"
    token_budget: int = Field(default=2200, ge=256, le=8000)


# ---------------------------------------------------------------------------
# MCP Streamable HTTP & optional Bearer auth middleware
# ---------------------------------------------------------------------------

def _mcp_bearer_token() -> str:
    env_name = cfg.mcp.bearer_token_env or "MCP_BEARER_TOKEN"
    return os.environ.get(env_name, "").strip()


def _check_bearer_header(auth_header: str) -> bool:
    expected = _mcp_bearer_token()
    if not expected:
        return True
    if not auth_header.lower().startswith("bearer "):
        return False
    provided = auth_header[7:].strip()
    return hmac.compare_digest(provided, expected)


mcp_server = None
mcp_http_app = None
if cfg.mcp.enabled:
    mcp_server, mcp_http_app = build_mcp_http_app(cfg, store, _get_provider_cached)


class _MCPDispatchMiddleware:
    """Pure ASGI router for /mcp (no 307 redirects, optional Bearer auth)."""

    def __init__(self, inner_app, mcp_app) -> None:
        self.inner_app = inner_app
        self.mcp_app = mcp_app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and self.mcp_app is not None:
            path = scope.get("path", "")
            if path == "/mcp" or path == "/mcp/":
                headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
                if not _check_bearer_header(headers.get("authorization", "")):
                    resp = JSONResponse(
                        status_code=401,
                        content={"error": f"Missing or invalid Bearer token ({cfg.mcp.bearer_token_env})."},
                    )
                    await resp(scope, receive, send)
                    return
                if path == "/mcp/":
                    scope = dict(scope, path="/mcp", raw_path=b"/mcp")
                await self.mcp_app(scope, receive, send)
                return
        await self.inner_app(scope, receive, send)


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    if mcp_server is not None:
        async with mcp_server.session_manager.run():
            yield
    else:
        yield


# ---------------------------------------------------------------------------
# App & routes
# ---------------------------------------------------------------------------

app = FastAPI(title="Local RAG Library", version="0.2.0", lifespan=_lifespan)
if mcp_http_app is not None:
    app.add_middleware(_MCPDispatchMiddleware, mcp_app=mcp_http_app)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/worker", include_in_schema=False)
def worker_page():
    return FileResponse(STATIC_DIR / "worker.html")


@app.websocket("/ws/nano-worker")
async def ws_nano_worker(websocket: WebSocket):
    if not is_loopback_direct(websocket):
        await websocket.close(code=1008, reason="Worker connections must originate directly from 127.0.0.1")
        return
    await nano_bridge.handle_worker_socket(websocket)


@app.get("/api/nano/status")
def api_nano_status():
    return nano_bridge.status()


@app.post("/api/nano/reset")
async def api_nano_reset():
    ok = await nano_bridge.send_reset()
    return {"ok": ok, "connected": nano_bridge.status()["connected"]}


@app.post("/api/nano/chat")
async def api_nano_chat(req: NanoChatRequest):
    if not nano_bridge.status()["connected"]:
        return JSONResponse(
            status_code=503,
            content={
                "error": "PC Gemini Nano worker tab is not connected. Run start-worker.bat (or open http://127.0.0.1:8765/worker) in desktop Chrome on the host PC."
            },
        )
    return StreamingResponse(
        nano_bridge.stream_generate(prompt=req.prompt, system_prompt=req.system_prompt),
        media_type="application/x-ndjson; charset=utf-8",
    )


@app.get("/api/health")
def api_health():
    return {
        "ok": True,
        "data_dir": str(cfg.paths.data_dir),
        "markdown_dir": str(cfg.paths.markdown_dir),
        "calibre_path": find_calibre(cfg.converter.calibre_path),
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        "embeddings": probe_embedding_status(cfg.embeddings),
        "ollama": _ollama_models(),
        "nano_bridge": nano_bridge.status(),
        "mcp": {
            "enabled": cfg.mcp.enabled,
            "path": "/mcp",
            "auth_required": bool(_mcp_bearer_token()),
            "bearer_token_env": cfg.mcp.bearer_token_env,
        },
        "gemini_api": gemini_api_status(cfg),
        "categories": CATEGORY_LABELS,
        "retrieval_defaults": {
            "top_k": cfg.retrieval.default_top_k,
            "token_budget": cfg.retrieval.default_context_token_budget,
        },
    }


def _require_tool_auth(request: Request) -> None:
    if not _check_bearer_header(request.headers.get("authorization", "")):
        raise HTTPException(status_code=401, detail=f"Missing or invalid Bearer token ({cfg.mcp.bearer_token_env}).")


@app.get("/api/tools/stats")
def api_tools_stats(request: Request):
    _require_tool_auth(request)
    return tool_library_stats(store, cfg)


@app.get("/api/tools/documents")
def api_tools_documents(
    request: Request,
    category: str = Query(default=""),
    query: str = Query(default=""),
    limit: int = Query(default=50, ge=1, le=200),
):
    _require_tool_auth(request)
    return tool_list_documents(store, category=category, query=query, limit=limit)


@app.post("/api/tools/search")
def api_tools_search(req: ToolSearchRequest, request: Request):
    _require_tool_auth(request)
    prov = None
    if req.mode in ("hybrid", "vector") and store.stats()["embedded_chunk_count"] > 0:
        prov, _ = _get_provider_cached()
    return tool_search_library(
        store,
        cfg,
        query=req.query,
        category=req.category,
        top_k=req.top_k,
        mode=req.mode,
        token_budget=req.token_budget,
        embedding_provider=prov,
    )


@app.get("/api/tools/read")
def api_tools_read(
    request: Request,
    doc_id: str = Query(...),
    start_chunk: int = Query(default=0, ge=0),
    count: int = Query(default=4, ge=1, le=20),
):
    _require_tool_auth(request)
    return tool_read_document_chunks(store, cfg, doc_id=doc_id, start_chunk=start_chunk, count=count)


@app.get("/api/tools/catalog")
def api_tools_catalog(
    request: Request,
    category: str = Query(default=""),
    status: str = Query(default=""),
):
    _require_tool_auth(request)
    return tool_list_catalog(cfg, store, category=category, status=status)


@app.get("/api/gemini/status")
def api_gemini_status():
    return gemini_api_status(cfg)


@app.post("/api/gemini/chat")
async def api_gemini_chat(req: GeminiChatRequest):
    if not gemini_api_status(cfg)["configured"]:
        return JSONResponse(
            status_code=503,
            content={
                "error": f"{cfg.gemini_api.api_key_env} is not set. Add it to .env or your environment and restart."
            },
        )
    return StreamingResponse(
        stream_gemini_chat(
            cfg=cfg,
            store=store,
            provider_getter=_get_provider_cached,
            prompt=req.prompt,
            model=req.model,
            system_prompt=req.system_prompt,
            temperature=req.temperature,
        ),
        media_type="application/x-ndjson; charset=utf-8",
    )


@app.get("/api/stats")
def api_stats():
    info = store.stats()
    info["catalog_count"] = len(load_catalog(cfg.paths.catalog_path))
    info["categories_map"] = CATEGORY_LABELS
    info["embeddings"] = probe_embedding_status(cfg.embeddings)
    return info


@app.get("/api/catalog")
def api_catalog(category: str | None = Query(default=None)):
    items = get_catalog_with_status(cfg, store)
    if category:
        items = [i for i in items if i["category"] == category]
    return {"items": items, "categories": CATEGORY_LABELS}


@app.post("/api/catalog/pull")
def api_catalog_pull(req: CatalogPullRequest):
    if not (req.ids or req.category or req.all):
        raise HTTPException(status_code=400, detail="Provide ids, category, or all=true.")
    label = (
        "Pull entire catalog"
        if req.all
        else (f"Pull category: {req.category}" if req.category else f"Pull {len(req.ids or [])} catalog item(s)")
    )

    def task(log):
        _reset_provider_cache()
        return pull_catalog_batch(
            cfg,
            store,
            source_ids=req.ids,
            category=req.category,
            pull_all=req.all,
            force=req.force,
            progress_cb=log,
        )

    job = jobs.submit("catalog_pull", label, task)
    return {"job_id": job.job_id, "status": job.status, "label": job.label}


@app.post("/api/catalog/check")
def api_catalog_check(req: CatalogCheckRequest):
    sources = load_catalog(cfg.paths.catalog_path)
    if req.category:
        sources = [s for s in sources if s.category == req.category]
    if req.ids:
        id_set = set(req.ids)
        sources = [s for s in sources if s.id in id_set]

    def task(log):
        results = []
        ok_n = 0
        for s in sources:
            url = s.subpaths[0] if (s.fetch_type == "github_raw_list" and s.subpaths) else s.url
            r = check_url_status(url, user_agent=cfg.fetcher.user_agent)
            r["id"] = s.id
            r["title"] = s.title
            if r.get("ok"):
                ok_n += 1
            log(f"{'OK  ' if r.get('ok') else 'FAIL'} [{r.get('status_code', 0)}] {s.id}")
            results.append(r)
        return {"checked": len(results), "ok": ok_n, "failed": len(results) - ok_n, "results": results}

    job = jobs.submit("catalog_check", f"Check {len(sources)} catalog URL(s)", task)
    return {"job_id": job.job_id, "status": job.status, "label": job.label}


@app.get("/api/documents")
def api_documents(category: str | None = Query(default=None)):
    docs = [d.to_dict() for d in store.list_documents(category=category)]
    return {"documents": docs, "categories": CATEGORY_LABELS}


@app.get("/api/documents/{doc_id}")
def api_document_detail(doc_id: str):
    doc = store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc.to_dict()


@app.get("/api/documents/{doc_id}/markdown")
def api_document_markdown(doc_id: str):
    doc = store.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    md_path = Path(doc.markdown_path)
    if not md_path.is_absolute():
        md_path = (cfg.paths.data_dir / doc.markdown_path).resolve()
    if cfg.paths.data_dir.resolve() not in md_path.parents or not md_path.exists():
        raise HTTPException(status_code=404, detail="Markdown file missing on disk")
    content = md_path.read_text(encoding="utf-8", errors="replace")
    return {
        "doc_id": doc.doc_id,
        "title": doc.title,
        "markdown_path": str(md_path),
        "content": content,
    }


@app.delete("/api/documents/{doc_id}")
def api_delete_document(doc_id: str, delete_files: bool = Query(default=False)):
    deleted = store.delete_document(doc_id, delete_files=delete_files)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"deleted": True, "doc_id": doc_id}


@app.post("/api/ingest/upload")
async def api_ingest_upload(
    files: list[UploadFile] = File(...),
    category: str = Form("custom"),
    title: str = Form(""),
    author: str = Form(""),
    license: str = Form("local/user-provided"),
    tags: str = Form(""),
):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    max_bytes = cfg.converter.max_upload_mb * 1024 * 1024
    staging_batch = Path(tempfile.mkdtemp(dir=str(cfg.paths.staging_dir), prefix="upload_"))
    saved: list[tuple[Path, str]] = []

    try:
        for uf in files:
            orig_name = Path(uf.filename or "document.txt").name
            ext = Path(orig_name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported file type '{ext}' for {orig_name}. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
                )
            dest = staging_batch / f"{slugify(Path(orig_name).stem)}{ext}"
            total = 0
            with open(dest, "wb") as out:
                while True:
                    chunk = await uf.read(1024 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=f"{orig_name} exceeds {cfg.converter.max_upload_mb} MB limit.",
                        )
                    out.write(chunk)
            saved.append((dest, orig_name))
    except Exception:
        shutil.rmtree(staging_batch, ignore_errors=True)
        raise

    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    single_title = title.strip() if len(saved) == 1 else ""
    single_author = author.strip() if len(saved) == 1 else ""

    def task(log):
        provider, pstatus = _get_provider_cached()
        log(f"Embedding provider: {pstatus}")
        ingested = []
        failed = []
        try:
            for path, orig_name in saved:
                log(f"Processing upload: {orig_name}")
                try:
                    res = ingest_local_file(
                        cfg,
                        store,
                        path,
                        category=category,
                        title=single_title,
                        author=single_author,
                        license_name=license,
                        tags=tag_list,
                        source_type="upload",
                        source_ref=orig_name,
                        copy_to_raw=cfg.converter.keep_raw,
                        provider=provider,
                        progress_cb=log,
                    )
                    ingested.append({
                        "doc_id": res["doc"]["doc_id"],
                        "title": res["doc"]["title"],
                        "chunks": res["doc"]["chunk_count"],
                        "markdown_path": res["doc"]["markdown_path"],
                        "warnings": res["warnings"],
                    })
                except Exception as exc:
                    failed.append({"file": orig_name, "error": str(exc)})
                    log(f"ERROR on {orig_name}: {exc}")
        finally:
            if cfg.converter.cleanup_staging:
                shutil.rmtree(staging_batch, ignore_errors=True)
        return {"ingested": ingested, "failed": failed}

    job = jobs.submit("upload", f"Ingest {len(saved)} uploaded file(s)", task)
    return {"job_id": job.job_id, "status": job.status, "label": job.label}


@app.post("/api/ingest/url")
def api_ingest_url(req: UrlIngestRequest):
    if req.mode not in ("auto", "direct", "crawl"):
        raise HTTPException(status_code=400, detail="mode must be auto, direct, or crawl.")

    def task(log):
        provider, pstatus = _get_provider_cached()
        log(f"Embedding provider: {pstatus}")
        res = ingest_url(
            cfg,
            store,
            req.url,
            category=req.category,
            title=req.title,
            author=req.author,
            license_name=req.license,
            tags=req.tags,
            mode=req.mode,
            max_pages=req.max_pages,
            allowed_prefix=req.allowed_prefix,
            provider=provider,
            progress_cb=log,
        )
        if req.save_to_catalog:
            doc = res["doc"]
            _append_to_catalog_yaml({
                "id": slugify(doc["title"], 48),
                "title": doc["title"],
                "category": doc["category"],
                "fetch_type": "crawl" if req.mode == "crawl" else "direct",
                "url": req.url,
                "allowed_prefix": req.allowed_prefix if req.mode == "crawl" else "",
                "max_pages": req.max_pages if req.mode == "crawl" else None,
                "format": doc["source_format"],
                "author": doc["author"],
                "license": doc["license"],
                "tags": doc["tags"],
                "description": f"Added from URL on {utc_now_iso()[:10]}",
            })
            log("Saved entry to catalog/sources.yaml")
        return res

    job = jobs.submit("url_ingest", f"Ingest URL: {req.url}", task)
    return {"job_id": job.job_id, "status": job.status, "label": job.label}


@app.post("/api/reindex")
def api_reindex(req: ReindexRequest):
    def task(log):
        _reset_provider_cache()
        return reindex_from_markdown(cfg, store, with_embeddings=req.with_embeddings, progress_cb=log)

    job = jobs.submit("reindex", "Reindex all Markdown documents", task)
    return {"job_id": job.job_id, "status": job.status, "label": job.label}


@app.post("/api/search")
def api_search(req: SearchRequest):
    if req.mode not in ("hybrid", "bm25", "vector"):
        raise HTTPException(status_code=400, detail="mode must be hybrid, bm25, or vector")
    provider = None
    pstatus = "bm25-only"
    if req.mode in ("hybrid", "vector"):
        stats = store.stats()
        if stats["embedded_chunk_count"] > 0:
            provider, pstatus = _get_provider_cached()
        else:
            pstatus = "no vectors indexed yet (using BM25)"

    hits = store.search_hybrid(
        req.query,
        top_k=req.top_k,
        category=req.category or None,
        doc_ids=req.doc_ids or None,
        mode=req.mode,
        embedding_provider=provider,
    )
    packet = build_context_packet(hits, token_budget=req.token_budget)
    return {
        "query": req.query,
        "mode": req.mode,
        "embedding_status": pstatus,
        "hits": [h.to_dict() for h in hits],
        "packet": packet,
    }


@app.get("/api/jobs")
def api_jobs():
    return {"jobs": jobs.list_jobs()}


@app.get("/api/jobs/{job_id}")
def api_job_detail(job_id: str):
    j = jobs.get_job(job_id)
    if not j:
        raise HTTPException(status_code=404, detail="Job not found")
    return j


@app.get("/api/ollama/models")
def api_ollama_models():
    return _ollama_models()


@app.post("/api/ollama/chat")
def api_ollama_chat(req: OllamaChatRequest):
    model = req.model or cfg.llm.ollama_default_model
    messages = []
    if req.system_prompt:
        messages.append({"role": "system", "content": req.system_prompt})
    messages.append({"role": "user", "content": req.prompt})

    try:
        upstream = requests.post(
            f"{cfg.llm.ollama_url.rstrip('/')}/api/chat",
            json={
                "model": model,
                "messages": messages,
                "stream": True,
                "options": {"temperature": req.temperature},
            },
            stream=True,
            timeout=120,
        )
        upstream.raise_for_status()
    except Exception as exc:
        return JSONResponse(status_code=502, content={"error": f"Ollama unreachable: {exc}"})

    def stream():
        import json as _json

        try:
            for line in upstream.iter_lines(decode_unicode=True):
                if not line:
                    continue
                try:
                    payload = _json.loads(line)
                    chunk = (payload.get("message") or {}).get("content", "")
                    if chunk:
                        yield chunk
                except Exception:
                    continue
        finally:
            upstream.close()

    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")
