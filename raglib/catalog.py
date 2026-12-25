"""Catalog loader, validator, and status inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .config import LibraryConfig
from .models import CatalogSource
from .store import RAGStore

CATEGORY_LABELS = {
    "programming-languages": "Programming Languages",
    "cs-math-textbooks": "CS & Math Textbooks",
    "systems-cli-networking": "Systems, CLI & Networking",
    "web-standards-docs": "Web Standards & Dev Docs",
    "custom": "Custom Uploads & URLs",
}


def load_catalog(catalog_path: Path) -> list[CatalogSource]:
    """Load and parse catalog/sources.yaml into CatalogSource records."""
    if not catalog_path.exists():
        return []
    raw = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return []
    entries = raw.get("sources") or []
    sources: list[CatalogSource] = []
    seen_ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sid = str(entry.get("id") or "").strip()
        if not sid or sid in seen_ids:
            continue
        seen_ids.add(sid)
        sources.append(
            CatalogSource(
                id=sid,
                title=str(entry.get("title") or sid).strip(),
                category=str(entry.get("category") or "custom").strip(),
                fetch_type=str(entry.get("fetch_type") or "direct").strip(),
                url=str(entry.get("url") or "").strip(),
                license=str(entry.get("license") or "unknown").strip(),
                format=str(entry.get("format") or "").strip(),
                author=str(entry.get("author") or "").strip(),
                description=str(entry.get("description") or "").strip(),
                tags=[str(t) for t in (entry.get("tags") or [])],
                max_pages=int(entry.get("max_pages") or 40),
                allowed_prefix=str(entry.get("allowed_prefix") or "").strip(),
                subpaths=[str(u) for u in (entry.get("subpaths") or [])],
                notes=str(entry.get("notes") or "").strip(),
                homepage=str(entry.get("homepage") or "").strip(),
            )
        )
    return sources


def get_catalog_with_status(cfg: LibraryConfig, store: RAGStore) -> list[dict[str, Any]]:
    """Return catalog entries enriched with current local ingestion status."""
    sources = load_catalog(cfg.paths.catalog_path)
    docs_by_cat_id = {d.catalog_id: d for d in store.list_documents() if d.catalog_id}
    out: list[dict[str, Any]] = []
    for src in sources:
        d = docs_by_cat_id.get(src.id)
        item = src.to_dict()
        item["category_label"] = CATEGORY_LABELS.get(src.category, src.category)
        if d:
            item["status"] = "indexed"
            item["doc_id"] = d.doc_id
            item["chunk_count"] = d.chunk_count
            item["token_count"] = d.token_count
            item["ingested_at"] = d.ingested_at
            item["markdown_path"] = d.markdown_path
            item["embedding_model"] = d.embedding_model
        else:
            item["status"] = "not_pulled"
            item["doc_id"] = ""
            item["chunk_count"] = 0
            item["token_count"] = 0
            item["ingested_at"] = ""
            item["markdown_path"] = ""
            item["embedding_model"] = ""
        out.append(item)
    return out


def find_catalog_source(cfg: LibraryConfig, source_id: str) -> CatalogSource | None:
    for src in load_catalog(cfg.paths.catalog_path):
        if src.id == source_id:
            return src
    return None
