"""Command-line interface for managing the local RAG library."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .catalog import get_catalog_with_status, load_catalog
from .config import load_config
from .converter import SUPPORTED_EXTENSIONS, convert_file, find_calibre
from .embeddings import get_embedding_provider, probe_embedding_status
from .fetcher import check_url_status
from .pipeline import (
    ingest_local_file,
    ingest_url,
    pull_catalog_batch,
    reindex_from_markdown,
)
from .store import RAGStore, build_context_packet


def _print(msg: str) -> None:
    print(msg, flush=True)


def cmd_catalog_list(args) -> int:
    cfg = load_config(args.config)
    store = RAGStore(cfg)
    items = get_catalog_with_status(cfg, store)
    if args.category:
        items = [i for i in items if i["category"] == args.category]
    if args.json:
        print(json.dumps(items, indent=2))
        return 0
    if not items:
        _print("No catalog entries match.")
        return 0
    for item in items:
        status = f"INDEXED ({item['chunk_count']} chunks)" if item["status"] == "indexed" else "not pulled"
        _print(f"[{item['category']}] {item['id']:<34} {status:<22} {item['title']} ({item['license']})")
    _print(f"\nTotal catalog entries: {len(items)}")
    return 0


def cmd_catalog_check(args) -> int:
    cfg = load_config(args.config)
    sources = load_catalog(cfg.paths.catalog_path)
    if args.category:
        sources = [s for s in sources if s.category == args.category]
    if args.ids:
        id_set = set(args.ids)
        sources = [s for s in sources if s.id in id_set]

    ok_count = 0
    bad_count = 0
    for src in sources:
        url = src.subpaths[0] if (src.fetch_type == "github_raw_list" and src.subpaths) else src.url
        res = check_url_status(url, user_agent=cfg.fetcher.user_agent)
        if res.get("ok"):
            ok_count += 1
            mark = "OK  "
        else:
            bad_count += 1
            mark = "FAIL"
        code = res.get("status_code", 0)
        ct = (res.get("content_type") or "").split(";")[0]
        extra = res.get("error") or ct
        _print(f"{mark} [{code:>3}] {src.id:<34} {extra}")
    _print(f"\nChecked {len(sources)} URLs: {ok_count} OK, {bad_count} failed.")
    return 0 if bad_count == 0 else 1


def cmd_catalog_pull(args) -> int:
    cfg = load_config(args.config)
    store = RAGStore(cfg)
    result = pull_catalog_batch(
        cfg,
        store,
        source_ids=args.ids or None,
        category=args.category or None,
        pull_all=args.all,
        force=args.force,
        progress_cb=_print,
    )
    _print(json.dumps(result, indent=2))
    return 0 if not result["failed"] else 1


def cmd_ingest(args) -> int:
    cfg = load_config(args.config)
    store = RAGStore(cfg)
    provider, pstatus = get_embedding_provider(cfg.embeddings)
    _print(f"Embedding provider: {pstatus}")
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]

    target = Path(args.path).resolve()
    files: list[Path] = []
    if target.is_dir():
        for p in sorted(target.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
                files.append(p)
    else:
        files = [target]

    if not files:
        _print(f"No supported files found at {target}")
        return 1

    errors = 0
    for idx, f in enumerate(files, start=1):
        _print(f"[{idx}/{len(files)}] Ingesting {f.name}")
        try:
            res = ingest_local_file(
                cfg,
                store,
                f,
                category=args.category,
                title=args.title if len(files) == 1 else "",
                author=args.author if len(files) == 1 else "",
                license_name=args.license,
                tags=tags,
                source_type="local",
                provider=provider,
                progress_cb=_print,
            )
            doc = res["doc"]
            _print(f"  -> {doc['markdown_path']} ({doc['chunk_count']} chunks, {doc['token_count']} tokens)")
            for w in res["warnings"]:
                _print(f"  WARN: {w}")
        except Exception as exc:
            errors += 1
            _print(f"  ERROR: {exc}")
    return 0 if errors == 0 else 1


def cmd_add_url(args) -> int:
    cfg = load_config(args.config)
    store = RAGStore(cfg)
    provider, pstatus = get_embedding_provider(cfg.embeddings)
    _print(f"Embedding provider: {pstatus}")
    tags = [t.strip() for t in (args.tags or "").split(",") if t.strip()]
    res = ingest_url(
        cfg,
        store,
        args.url,
        category=args.category,
        title=args.title or "",
        author=args.author or "",
        license_name=args.license,
        tags=tags,
        mode=args.mode,
        max_pages=args.max_pages,
        allowed_prefix=args.prefix or "",
        provider=provider,
        progress_cb=_print,
    )
    _print(json.dumps(res["doc"], indent=2))
    return 0


def cmd_to_markdown(args) -> int:
    cfg = load_config(args.config)
    conv = convert_file(
        args.input,
        calibre_path=cfg.converter.calibre_path,
        staging_dir=cfg.paths.staging_dir,
    )
    out_path = Path(args.output) if args.output else Path(args.input).with_suffix(".clean.md")
    out_path.write_text(conv.markdown, encoding="utf-8")
    _print(f"Converted via {conv.converter_used} -> {out_path} ({len(conv.markdown)} chars)")
    for w in conv.warnings:
        _print(f"WARN: {w}")
    return 0


def cmd_reindex(args) -> int:
    cfg = load_config(args.config)
    store = RAGStore(cfg)
    res = reindex_from_markdown(
        cfg,
        store,
        with_embeddings=not args.no_embeddings,
        progress_cb=_print,
    )
    _print(json.dumps(res, indent=2))
    return 0 if not res["errors"] else 1


def cmd_search(args) -> int:
    cfg = load_config(args.config)
    store = RAGStore(cfg)
    provider = None
    if args.mode in ("hybrid", "vector"):
        provider, _ = get_embedding_provider(cfg.embeddings)
    hits = store.search_hybrid(
        args.query,
        top_k=args.top_k,
        category=args.category or None,
        mode=args.mode,
        embedding_provider=provider,
    )
    if args.json:
        packet = build_context_packet(hits, token_budget=args.budget)
        print(json.dumps({"hits": [h.to_dict() for h in hits], "packet": packet}, indent=2))
        return 0
    if not hits:
        _print("No matching chunks found.")
        return 0
    for i, h in enumerate(hits, start=1):
        _print(f"[{i}] {h.title} — {h.heading} (score={h.score:.4f}, bm25={h.bm25_rank}, vec={h.vector_rank})")
        snippet = h.content.replace("\n", " ")[:260]
        _print(f"    {snippet}...")
    return 0


def cmd_stats(args) -> int:
    cfg = load_config(args.config)
    store = RAGStore(cfg)
    info = store.stats()
    info["embeddings"] = probe_embedding_status(cfg.embeddings)
    info["calibre_path"] = find_calibre(cfg.converter.calibre_path)
    info["catalog_count"] = len(load_catalog(cfg.paths.catalog_path))
    _print(json.dumps(info, indent=2))
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    cfg = load_config(args.config)
    host = args.host or cfg.server.host
    port = args.port or cfg.server.port
    _print(f"Local RAG Library running at http://{host}:{port}")
    uvicorn.run("server.app:app", host=host, port=port, reload=args.reload)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="raglib", description="Local RAG Library CLI")
    p.add_argument("--config", help="Optional path to config.yaml", default=None)
    sub = p.add_subparsers(dest="command", required=True)

    cat = sub.add_parser("catalog", help="Manage the curated open-license catalog")
    cat_sub = cat.add_subparsers(dest="catalog_cmd", required=True)

    cl = cat_sub.add_parser("list", help="List catalog entries and local status")
    cl.add_argument("--category", default="")
    cl.add_argument("--json", action="store_true")
    cl.set_defaults(func=cmd_catalog_list)

    cc = cat_sub.add_parser("check", help="Check reachability of catalog URLs without downloading")
    cc.add_argument("--category", default="")
    cc.add_argument("ids", nargs="*")
    cc.set_defaults(func=cmd_catalog_check)

    cp = cat_sub.add_parser("pull", help="Download, convert to Markdown, chunk, and index catalog entries")
    cp.add_argument("--category", default="")
    cp.add_argument("--all", action="store_true")
    cp.add_argument("--force", action="store_true")
    cp.add_argument("ids", nargs="*")
    cp.set_defaults(func=cmd_catalog_pull)

    ing = sub.add_parser("ingest", help="Ingest a local file or directory")
    ing.add_argument("path")
    ing.add_argument("--category", default="custom")
    ing.add_argument("--title", default="")
    ing.add_argument("--author", default="")
    ing.add_argument("--license", default="local/user-provided")
    ing.add_argument("--tags", default="")
    ing.set_defaults(func=cmd_ingest)

    au = sub.add_parser("add-url", help="Fetch and ingest a URL or crawl a docs prefix")
    au.add_argument("url")
    au.add_argument("--category", default="custom")
    au.add_argument("--title", default="")
    au.add_argument("--author", default="")
    au.add_argument("--license", default="web/check-source")
    au.add_argument("--tags", default="")
    au.add_argument("--mode", choices=["auto", "direct", "crawl"], default="auto")
    au.add_argument("--max-pages", type=int, default=40)
    au.add_argument("--prefix", default="")
    au.set_defaults(func=cmd_add_url)

    tm = sub.add_parser("to-markdown", help="Convert a single file to clean Markdown without indexing")
    tm.add_argument("input")
    tm.add_argument("-o", "--output", default="")
    tm.set_defaults(func=cmd_to_markdown)

    ri = sub.add_parser("reindex", help="Rebuild SQLite index from canonical Markdown files")
    ri.add_argument("--no-embeddings", action="store_true")
    ri.set_defaults(func=cmd_reindex)

    sr = sub.add_parser("search", help="Search the local RAG index")
    sr.add_argument("query")
    sr.add_argument("-k", "--top-k", type=int, default=5)
    sr.add_argument("--category", default="")
    sr.add_argument("--mode", choices=["hybrid", "bm25", "vector"], default="hybrid")
    sr.add_argument("--budget", type=int, default=2200)
    sr.add_argument("--json", action="store_true")
    sr.set_defaults(func=cmd_search)

    st = sub.add_parser("stats", help="Show library and environment stats")
    st.set_defaults(func=cmd_stats)

    sv = sub.add_parser("serve", help="Start the local FastAPI + Gemini Nano web UI")
    sv.add_argument("--host", default="")
    sv.add_argument("--port", type=int, default=0)
    sv.add_argument("--reload", action="store_true")
    sv.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
