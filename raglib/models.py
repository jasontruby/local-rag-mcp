"""Shared data models for documents, chunks, catalog sources, and search hits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class ConversionResult:
    title: str
    markdown: str
    author: str = ""
    source_format: str = ""
    converter_used: str = ""
    warnings: list[str] = field(default_factory=list)
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkRecord:
    chunk_id: str
    doc_id: str
    chunk_index: int
    heading: str
    content: str
    token_count: int
    char_count: int
    content_hash: str


@dataclass
class DocumentRecord:
    doc_id: str
    title: str
    category: str
    source_type: str  # "catalog" | "url" | "upload" | "local"
    source_ref: str
    license: str = "unknown"
    author: str = ""
    tags: list[str] = field(default_factory=list)
    source_format: str = ""
    converter_used: str = ""
    raw_path: str = ""
    markdown_path: str = ""
    sha256: str = ""
    token_count: int = 0
    chunk_count: int = 0
    char_count: int = 0
    catalog_id: str = ""
    embedding_model: str = ""
    ingested_at: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SearchHit:
    chunk_id: str
    doc_id: str
    title: str
    category: str
    heading: str
    content: str
    token_count: int
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    source_ref: str = ""
    markdown_path: str = ""
    license: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CatalogSource:
    id: str
    title: str
    category: str
    fetch_type: str  # "direct" | "html" | "crawl" | "git_archive" | "github_raw_list"
    url: str
    license: str
    format: str = ""
    author: str = ""
    description: str = ""
    tags: list[str] = field(default_factory=list)
    max_pages: int = 40
    allowed_prefix: str = ""
    subpaths: list[str] = field(default_factory=list)
    notes: str = ""
    homepage: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
