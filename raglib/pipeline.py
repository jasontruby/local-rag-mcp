"""End-to-end ingestion, conversion, chunking, embedding, and reindex pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Callable

from .catalog import find_catalog_source, load_catalog
from .chunker import chunk_markdown
from .config import LibraryConfig
from .converter import convert_file
from .embeddings import EmbeddingProvider, get_embedding_provider
from .fetcher import fetch_crawl_to_markdown, fetch_raw_list_to_markdown, fetch_url
from .markdown_clean import (
    clean_markdown,
    compute_sha256_file,
    compute_sha256_text,
    parse_frontmatter,
    render_frontmatter,
    slugify,
)
from .models import CatalogSource, DocumentRecord
from .store import RAGStore, utc_now_iso

ProgressFn = Callable[[str], None]


def _rel_to_data(cfg: LibraryConfig, path: Path) -> str:
    try:
        return path.resolve().relative_to(cfg.paths.data_dir.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _safe_category(category: str) -> str:
    return slugify(category or "custom", max_len=40)


def _write_canonical_markdown(
    cfg: LibraryConfig,
    *,
    doc_id: str,
    category: str,
    metadata: dict,
    body: str,
) -> Path:
    cat_dir = cfg.paths.markdown_dir / _safe_category(category)
    cat_dir.mkdir(parents=True, exist_ok=True)
    target = cat_dir / f"{slugify(doc_id)}.md"
    full_md = render_frontmatter(metadata, body)
    target.write_text(full_md, encoding="utf-8")
    return target


def _embed_chunks_if_available(
    cfg: LibraryConfig,
    chunks,
    provider: EmbeddingProvider | None,
    progress_cb: ProgressFn | None = None,
):
    if provider is None or not chunks:
        return None, ""
    if progress_cb:
        progress_cb(f"Generating embeddings for {len(chunks)} chunks via {provider.model_name}...")
    texts = [c.content for c in chunks]
    batch = max(1, cfg.embeddings.batch_size)
    import numpy as np

    mats = []
    for i in range(0, len(texts), batch):
        mats.append(provider.embed_texts(texts[i : i + batch]))
    return np.vstack(mats), provider.model_name


def _index_markdown_content(
    cfg: LibraryConfig,
    store: RAGStore,
    *,
    doc_id: str,
    title: str,
    category: str,
    source_type: str,
    source_ref: str,
    body: str,
    license_name: str = "unknown",
    author: str = "",
    tags: list[str] | None = None,
    source_format: str = "md",
    converter_used: str = "direct",
    raw_path: Path | None = None,
    sha256: str = "",
    catalog_id: str = "",
    notes: str = "",
    extra_warnings: list[str] | None = None,
    provider: EmbeddingProvider | None = None,
    progress_cb: ProgressFn | None = None,
) -> dict:
    tags_list = tags or []
    cleaned_body = clean_markdown(body)
    if not cleaned_body.strip():
        raise ValueError(f"No readable text extracted for '{title}'.")

    file_sha = sha256 or compute_sha256_text(cleaned_body)
    ingested_at = utc_now_iso()
    md_meta = {
        "id": doc_id,
        "title": title,
        "author": author,
        "category": _safe_category(category),
        "license": license_name,
        "source_type": source_type,
        "source": source_ref,
        "catalog_id": catalog_id,
        "source_format": source_format,
        "converter": converter_used,
        "tags": tags_list,
        "sha256": file_sha,
        "ingested_at": ingested_at,
        "notes": notes,
    }
    md_path = _write_canonical_markdown(
        cfg, doc_id=doc_id, category=category, metadata=md_meta, body=cleaned_body
    )

    if progress_cb:
        progress_cb(f"Chunking '{title}'...")
    chunks = chunk_markdown(
        doc_id=doc_id,
        markdown_body=cleaned_body,
        title=title,
        target_tokens=cfg.chunking.target_tokens,
        max_tokens=cfg.chunking.max_tokens,
        min_tokens=cfg.chunking.min_tokens,
        overlap_tokens=cfg.chunking.overlap_tokens,
        include_breadcrumb=cfg.chunking.include_breadcrumb,
    )
    if not chunks:
        raise ValueError(f"Chunker produced 0 chunks for '{title}'.")

    embeddings, model_name = _embed_chunks_if_available(cfg, chunks, provider, progress_cb=progress_cb)

    doc = DocumentRecord(
        doc_id=doc_id,
        title=title,
        category=_safe_category(category),
        source_type=source_type,
        source_ref=source_ref,
        license=license_name,
        author=author,
        tags=tags_list,
        source_format=source_format,
        converter_used=converter_used,
        raw_path=_rel_to_data(cfg, raw_path) if raw_path else "",
        markdown_path=_rel_to_data(cfg, md_path),
        sha256=file_sha,
        catalog_id=catalog_id,
        ingested_at=ingested_at,
        notes=notes,
    )
    store.upsert_document(doc, chunks, embeddings=embeddings, embedding_model=model_name)
    return {
        "doc": doc.to_dict(),
        "warnings": extra_warnings or [],
    }


def ingest_local_file(
    cfg: LibraryConfig,
    store: RAGStore,
    file_path: str | Path,
    *,
    category: str = "custom",
    title: str = "",
    author: str = "",
    license_name: str = "local/user-provided",
    tags: list[str] | None = None,
    source_type: str = "upload",
    source_ref: str = "",
    catalog_id: str = "",
    doc_id: str = "",
    notes: str = "",
    copy_to_raw: bool | None = None,
    provider: EmbeddingProvider | None = None,
    progress_cb: ProgressFn | None = None,
) -> dict:
    """Convert any supported local file to clean Markdown, chunk, embed, and index."""
    src = Path(file_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"File not found: {src}")

    keep_raw = cfg.converter.keep_raw if copy_to_raw is None else copy_to_raw
    cat = _safe_category(category)
    file_sha = compute_sha256_file(src)

    raw_dest: Path | None = None
    if keep_raw:
        raw_dir = cfg.paths.raw_dir / cat
        raw_dir.mkdir(parents=True, exist_ok=True)
        dest_name = f"{slugify(src.stem)}{src.suffix.lower()}"
        raw_dest = (raw_dir / dest_name).resolve()
        if raw_dest != src:
            shutil.copy2(src, raw_dest)
    else:
        raw_dest = src

    if progress_cb:
        progress_cb(f"Converting {src.name} to clean Markdown...")
    conv = convert_file(
        raw_dest,
        calibre_path=cfg.converter.calibre_path,
        staging_dir=cfg.paths.staging_dir,
    )

    final_title = (title or conv.title or src.stem).strip()
    final_author = (author or conv.author or "").strip()
    final_doc_id = doc_id or catalog_id or f"{cat}-{slugify(final_title, 56)}-{file_sha[:8]}"

    return _index_markdown_content(
        cfg,
        store,
        doc_id=final_doc_id,
        title=final_title,
        category=cat,
        source_type=source_type,
        source_ref=source_ref or src.name,
        body=conv.markdown,
        license_name=license_name,
        author=final_author,
        tags=tags,
        source_format=conv.source_format,
        converter_used=conv.converter_used,
        raw_path=raw_dest if keep_raw else None,
        sha256=file_sha,
        catalog_id=catalog_id,
        notes=notes,
        extra_warnings=conv.warnings,
        provider=provider,
        progress_cb=progress_cb,
    )


def ingest_url(
    cfg: LibraryConfig,
    store: RAGStore,
    url: str,
    *,
    category: str = "custom",
    title: str = "",
    author: str = "",
    license_name: str = "web/check-source",
    tags: list[str] | None = None,
    mode: str = "auto",  # "auto" | "direct" | "crawl"
    max_pages: int | None = None,
    allowed_prefix: str = "",
    catalog_id: str = "",
    doc_id: str = "",
    notes: str = "",
    provider: EmbeddingProvider | None = None,
    progress_cb: ProgressFn | None = None,
) -> dict:
    """Fetch a URL (single file, webpage, or bounded doc crawl), convert to clean Markdown, and index."""
    cat = _safe_category(category)
    if mode == "crawl":
        artifact = fetch_crawl_to_markdown(
            url,
            allowed_prefix=allowed_prefix,
            max_pages=max_pages or cfg.fetcher.default_crawl_max_pages,
            delay_seconds=cfg.fetcher.default_crawl_delay_seconds,
            timeout=cfg.fetcher.timeout_seconds,
            max_retries=cfg.fetcher.max_retries,
            user_agent=cfg.fetcher.user_agent,
            progress_cb=progress_cb,
        )
        final_title = (title or artifact.title or url).strip()
        final_doc_id = doc_id or catalog_id or f"{cat}-{slugify(final_title, 56)}-{compute_sha256_text(url)[:8]}"
        return _index_markdown_content(
            cfg,
            store,
            doc_id=final_doc_id,
            title=final_title,
            category=cat,
            source_type="catalog" if catalog_id else "url",
            source_ref=url,
            body=artifact.markdown,
            license_name=license_name,
            author=author or artifact.author,
            tags=tags,
            source_format="html-crawl",
            converter_used=f"crawl({artifact.pages_fetched}p)+markdownify",
            catalog_id=catalog_id,
            notes=notes,
            provider=provider,
            progress_cb=progress_cb,
        )

    if progress_cb:
        progress_cb(f"Downloading {url}...")
    raw_dir = cfg.paths.raw_dir / cat
    artifact = fetch_url(
        url,
        raw_dir,
        suggested_name=catalog_id or title or None,
        timeout=cfg.fetcher.timeout_seconds,
        max_download_mb=cfg.fetcher.max_download_mb,
        max_retries=cfg.fetcher.max_retries,
        user_agent=cfg.fetcher.user_agent,
    )
    assert artifact.local_path is not None
    final_doc_id = doc_id or catalog_id or f"{cat}-{slugify(title or artifact.local_path.stem, 56)}-{compute_sha256_text(url)[:8]}"
    return ingest_local_file(
        cfg,
        store,
        artifact.local_path,
        category=cat,
        title=title,
        author=author,
        license_name=license_name,
        tags=tags,
        source_type="catalog" if catalog_id else "url",
        source_ref=url,
        catalog_id=catalog_id,
        doc_id=final_doc_id,
        notes=notes,
        copy_to_raw=True,
        provider=provider,
        progress_cb=progress_cb,
    )


def pull_catalog_source(
    cfg: LibraryConfig,
    store: RAGStore,
    source: CatalogSource | str,
    *,
    force: bool = False,
    provider: EmbeddingProvider | None = None,
    progress_cb: ProgressFn | None = None,
) -> dict:
    """Pull, convert to Markdown, chunk, embed, and index a single catalog source."""
    if isinstance(source, str):
        found = find_catalog_source(cfg, source)
        if not found:
            raise KeyError(f"Unknown catalog source id: '{source}'")
        src = found
    else:
        src = source

    existing = store.find_by_catalog_id(src.id)
    if existing and not force:
        return {"skipped": True, "doc": existing.to_dict(), "warnings": ["Already indexed; pass force=True to re-pull."]}

    if src.fetch_type == "github_raw_list" and src.subpaths:
        artifact = fetch_raw_list_to_markdown(
            src.subpaths,
            title=src.title,
            timeout=cfg.fetcher.timeout_seconds,
            max_retries=cfg.fetcher.max_retries,
            delay_seconds=0.2,
            user_agent=cfg.fetcher.user_agent,
            progress_cb=progress_cb,
        )
        return _index_markdown_content(
            cfg,
            store,
            doc_id=src.id,
            title=src.title,
            category=src.category,
            source_type="catalog",
            source_ref=src.url,
            body=artifact.markdown,
            license_name=src.license,
            author=src.author,
            tags=src.tags,
            source_format="md-bundle",
            converter_used=f"raw-list({artifact.pages_fetched}f)",
            catalog_id=src.id,
            notes=src.notes,
            provider=provider,
            progress_cb=progress_cb,
        )

    mode = "crawl" if src.fetch_type == "crawl" else "direct"
    return ingest_url(
        cfg,
        store,
        src.url,
        category=src.category,
        title=src.title,
        author=src.author,
        license_name=src.license,
        tags=src.tags,
        mode=mode,
        max_pages=src.max_pages,
        allowed_prefix=src.allowed_prefix,
        catalog_id=src.id,
        doc_id=src.id,
        notes=src.notes,
        provider=provider,
        progress_cb=progress_cb,
    )


def pull_catalog_batch(
    cfg: LibraryConfig,
    store: RAGStore,
    *,
    source_ids: list[str] | None = None,
    category: str | None = None,
    pull_all: bool = False,
    force: bool = False,
    progress_cb: ProgressFn | None = None,
) -> dict:
    """Pull a batch of catalog items, continuing cleanly if one fails."""
    all_sources = load_catalog(cfg.paths.catalog_path)
    selected: list[CatalogSource] = []
    if source_ids:
        id_set = set(source_ids)
        selected = [s for s in all_sources if s.id in id_set]
    elif category:
        selected = [s for s in all_sources if s.category == category]
    elif pull_all:
        selected = all_sources
    else:
        raise ValueError("Specify source_ids, category, or pull_all=True.")

    provider, provider_status = get_embedding_provider(cfg.embeddings)
    if progress_cb:
        progress_cb(f"Embedding provider: {provider_status}")

    succeeded: list[dict] = []
    skipped: list[dict] = []
    failed: list[dict] = []

    for idx, src in enumerate(selected, start=1):
        if progress_cb:
            progress_cb(f"[{idx}/{len(selected)}] Processing catalog item: {src.title}")
        try:
            res = pull_catalog_source(cfg, store, src, force=force, provider=provider, progress_cb=progress_cb)
            if res.get("skipped"):
                skipped.append({"id": src.id, "title": src.title})
            else:
                succeeded.append({"id": src.id, "title": src.title, "chunks": res["doc"]["chunk_count"]})
        except Exception as exc:
            failed.append({"id": src.id, "title": src.title, "error": str(exc)})
            if progress_cb:
                progress_cb(f"  ERROR on {src.id}: {exc}")

    return {
        "total": len(selected),
        "embedding_status": provider_status,
        "succeeded": succeeded,
        "skipped": skipped,
        "failed": failed,
    }


def reindex_from_markdown(
    cfg: LibraryConfig,
    store: RAGStore,
    *,
    with_embeddings: bool = True,
    progress_cb: ProgressFn | None = None,
) -> dict:
    """Rebuild the SQLite RAG index directly from canonical Markdown files on disk."""
    provider: EmbeddingProvider | None = None
    provider_status = "disabled"
    if with_embeddings:
        provider, provider_status = get_embedding_provider(cfg.embeddings)

    md_files = sorted(cfg.paths.markdown_dir.rglob("*.md"))
    count = 0
    errors: list[dict] = []

    for idx, md_path in enumerate(md_files, start=1):
        if progress_cb:
            progress_cb(f"[{idx}/{len(md_files)}] Indexing {md_path.name}")
        try:
            raw = md_path.read_text(encoding="utf-8", errors="replace")
            meta, body = parse_frontmatter(raw)
            rel_cat = md_path.parent.name if md_path.parent != cfg.paths.markdown_dir else "custom"
            category = str(meta.get("category") or rel_cat)
            title = str(meta.get("title") or md_path.stem.replace("-", " ").title())
            doc_id = str(meta.get("id") or f"{category}-{slugify(md_path.stem)}")

            chunks = chunk_markdown(
                doc_id=doc_id,
                markdown_body=body,
                title=title,
                target_tokens=cfg.chunking.target_tokens,
                max_tokens=cfg.chunking.max_tokens,
                min_tokens=cfg.chunking.min_tokens,
                overlap_tokens=cfg.chunking.overlap_tokens,
                include_breadcrumb=cfg.chunking.include_breadcrumb,
            )
            if not chunks:
                continue
            embeddings, model_name = _embed_chunks_if_available(cfg, chunks, provider, progress_cb=progress_cb)
            doc = DocumentRecord(
                doc_id=doc_id,
                title=title,
                category=_safe_category(category),
                source_type=str(meta.get("source_type") or "local"),
                source_ref=str(meta.get("source") or md_path.name),
                license=str(meta.get("license") or "unknown"),
                author=str(meta.get("author") or ""),
                tags=[str(t) for t in (meta.get("tags") or [])],
                source_format=str(meta.get("source_format") or "md"),
                converter_used=str(meta.get("converter") or "markdown"),
                markdown_path=_rel_to_data(cfg, md_path),
                sha256=str(meta.get("sha256") or compute_sha256_text(body)),
                catalog_id=str(meta.get("catalog_id") or ""),
                ingested_at=str(meta.get("ingested_at") or utc_now_iso()),
                notes=str(meta.get("notes") or ""),
            )
            store.upsert_document(doc, chunks, embeddings=embeddings, embedding_model=model_name)
            count += 1
        except Exception as exc:
            errors.append({"file": str(md_path), "error": str(exc)})

    return {"indexed": count, "embedding_status": provider_status, "errors": errors}
