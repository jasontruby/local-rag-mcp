"""SQLite hybrid RAG store: WAL mode, FTS5 BM25, float32 vector search, and RRF fusion."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .config import LibraryConfig
from .embeddings import EmbeddingProvider
from .markdown_clean import count_tokens
from .models import ChunkRecord, DocumentRecord, SearchHit

_SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    category TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    license TEXT DEFAULT 'unknown',
    author TEXT DEFAULT '',
    tags_json TEXT DEFAULT '[]',
    source_format TEXT DEFAULT '',
    converter_used TEXT DEFAULT '',
    raw_path TEXT DEFAULT '',
    markdown_path TEXT DEFAULT '',
    sha256 TEXT DEFAULT '',
    token_count INTEGER DEFAULT 0,
    chunk_count INTEGER DEFAULT 0,
    char_count INTEGER DEFAULT 0,
    catalog_id TEXT DEFAULT '',
    embedding_model TEXT DEFAULT '',
    ingested_at TEXT DEFAULT '',
    notes TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    heading TEXT DEFAULT '',
    content TEXT NOT NULL,
    token_count INTEGER DEFAULT 0,
    char_count INTEGER DEFAULT 0,
    content_hash TEXT DEFAULT '',
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_docs_category ON documents(category);
CREATE INDEX IF NOT EXISTS idx_docs_catalog_id ON documents(catalog_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    doc_id UNINDEXED,
    title,
    heading,
    category,
    content,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id TEXT PRIMARY KEY,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vector BLOB NOT NULL,
    FOREIGN KEY (chunk_id) REFERENCES chunks(chunk_id) ON DELETE CASCADE
);
"""

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_+#]+")
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "to", "in", "on", "for", "with", "at", "by", "from", "as", "or",
    "and", "but", "if", "it", "this", "that", "how", "what", "when", "where",
    "why", "which", "who", "can", "could", "should", "would", "do", "does",
}


def sanitize_fts_query(query: str) -> str:
    """Turn arbitrary user queries (including code symbols) into safe FTS5 MATCH queries."""
    tokens = _FTS_TOKEN_RE.findall(query or "")
    if not tokens:
        return ""
    # Prefer informative tokens, keeping all tokens if filtering removes everything
    filtered = [t for t in tokens if t.lower() not in _STOPWORDS and len(t) >= 2]
    use_tokens = filtered if filtered else tokens
    # Deduplicate preserving order, cap to 16 terms
    seen: set[str] = set()
    terms: list[str] = []
    for t in use_tokens:
        low = t.lower()
        if low in seen:
            continue
        seen.add(low)
        # Double-quote each token so FTS5 operators (AND/OR/NOT/NEAR/C++) never break parsing
        safe = t.replace('"', '""')
        terms.append(f'"{safe}"')
        if len(terms) >= 16:
            break
    return " OR ".join(terms)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class RAGStore:
    """Thread-safe SQLite + FTS5 + vector store paired with manifest.json."""

    def __init__(self, cfg: LibraryConfig) -> None:
        self.cfg = cfg
        self.db_path = cfg.paths.db_path
        self.manifest_path = cfg.paths.manifest_path
        self._lock = threading.RLock()
        cfg.paths.ensure_dirs()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.executescript(_SCHEMA_SQL)
                conn.commit()
            finally:
                conn.close()

    def _row_to_doc(self, row: sqlite3.Row) -> DocumentRecord:
        try:
            tags = json.loads(row["tags_json"] or "[]")
        except json.JSONDecodeError:
            tags = []
        return DocumentRecord(
            doc_id=row["doc_id"],
            title=row["title"],
            category=row["category"],
            source_type=row["source_type"],
            source_ref=row["source_ref"],
            license=row["license"] or "unknown",
            author=row["author"] or "",
            tags=tags,
            source_format=row["source_format"] or "",
            converter_used=row["converter_used"] or "",
            raw_path=row["raw_path"] or "",
            markdown_path=row["markdown_path"] or "",
            sha256=row["sha256"] or "",
            token_count=int(row["token_count"] or 0),
            chunk_count=int(row["chunk_count"] or 0),
            char_count=int(row["char_count"] or 0),
            catalog_id=row["catalog_id"] or "",
            embedding_model=row["embedding_model"] or "",
            ingested_at=row["ingested_at"] or "",
            notes=row["notes"] or "",
        )

    def sync_manifest(self) -> None:
        """Write a clean human-readable manifest.json mirroring the SQLite document registry."""
        docs = [d.to_dict() for d in self.list_documents()]
        payload = {
            "updated_at": utc_now_iso(),
            "document_count": len(docs),
            "total_chunks": sum(d["chunk_count"] for d in docs),
            "total_tokens": sum(d["token_count"] for d in docs),
            "documents": docs,
        }
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self.manifest_path)

    def upsert_document(
        self,
        doc: DocumentRecord,
        chunks: list[ChunkRecord],
        embeddings: np.ndarray | None = None,
        embedding_model: str = "",
    ) -> None:
        """Atomically replace a document, its chunks, FTS5 entries, and optional vectors."""
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError(f"Embeddings count ({len(embeddings)}) != chunks count ({len(chunks)})")

        doc.chunk_count = len(chunks)
        doc.token_count = sum(c.token_count for c in chunks)
        doc.char_count = sum(c.char_count for c in chunks)
        doc.embedding_model = embedding_model if embeddings is not None else ""
        if not doc.ingested_at:
            doc.ingested_at = utc_now_iso()

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc.doc_id,))
                conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc.doc_id,))

                conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, title, category, source_type, source_ref, license, author,
                        tags_json, source_format, converter_used, raw_path, markdown_path,
                        sha256, token_count, chunk_count, char_count, catalog_id,
                        embedding_model, ingested_at, notes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.doc_id, doc.title, doc.category, doc.source_type, doc.source_ref,
                        doc.license, doc.author, json.dumps(doc.tags), doc.source_format,
                        doc.converter_used, doc.raw_path, doc.markdown_path, doc.sha256,
                        doc.token_count, doc.chunk_count, doc.char_count, doc.catalog_id,
                        doc.embedding_model, doc.ingested_at, doc.notes,
                    ),
                )

                conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, chunk_index, heading, content,
                        token_count, char_count, content_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            c.chunk_id, c.doc_id, c.chunk_index, c.heading, c.content,
                            c.token_count, c.char_count, c.content_hash,
                        )
                        for c in chunks
                    ],
                )

                conn.executemany(
                    """
                    INSERT INTO chunks_fts (chunk_id, doc_id, title, heading, category, content)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (c.chunk_id, c.doc_id, doc.title, c.heading, doc.category, c.content)
                        for c in chunks
                    ],
                )

                if embeddings is not None and len(chunks) > 0:
                    dim = int(embeddings.shape[1])
                    conn.executemany(
                        """
                        INSERT INTO chunk_embeddings (chunk_id, model, dim, vector)
                        VALUES (?, ?, ?, ?)
                        """,
                        [
                            (
                                c.chunk_id,
                                embedding_model,
                                dim,
                                np.asarray(embeddings[i], dtype=np.float32).tobytes(),
                            )
                            for i, c in enumerate(chunks)
                        ],
                    )
                conn.commit()
            finally:
                conn.close()
            self.sync_manifest()

    def save_chunk_embeddings(
        self,
        doc_id: str,
        chunk_ids: list[str],
        embeddings: np.ndarray,
        model_name: str,
    ) -> None:
        if len(chunk_ids) != len(embeddings):
            raise ValueError("chunk_ids and embeddings length mismatch")
        dim = int(embeddings.shape[1])
        with self._lock:
            conn = self._connect()
            try:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO chunk_embeddings (chunk_id, model, dim, vector)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        (cid, model_name, dim, np.asarray(embeddings[i], dtype=np.float32).tobytes())
                        for i, cid in enumerate(chunk_ids)
                    ],
                )
                conn.execute(
                    "UPDATE documents SET embedding_model = ? WHERE doc_id = ?",
                    (model_name, doc_id),
                )
                conn.commit()
            finally:
                conn.close()
            self.sync_manifest()

    def delete_document(self, doc_id: str, *, delete_files: bool = False) -> bool:
        doc = self.get_document(doc_id)
        if doc is None:
            return False
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM chunks_fts WHERE doc_id = ?", (doc_id,))
                cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                conn.commit()
                deleted = cur.rowcount > 0
            finally:
                conn.close()
            if deleted:
                if delete_files:
                    for rel in (doc.markdown_path, doc.raw_path):
                        if not rel:
                            continue
                        p = Path(rel)
                        if not p.is_absolute():
                            p = (self.cfg.paths.data_dir / rel).resolve()
                        if p.exists() and self.cfg.paths.data_dir in p.parents:
                            p.unlink(missing_ok=True)
                self.sync_manifest()
            return deleted

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,)).fetchone()
            return self._row_to_doc(row) if row else None
        finally:
            conn.close()

    def find_by_catalog_id(self, catalog_id: str) -> DocumentRecord | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM documents WHERE catalog_id = ? LIMIT 1", (catalog_id,)
            ).fetchone()
            return self._row_to_doc(row) if row else None
        finally:
            conn.close()

    def list_documents(self, *, category: str | None = None) -> list[DocumentRecord]:
        conn = self._connect()
        try:
            if category:
                rows = conn.execute(
                    "SELECT * FROM documents WHERE category = ? ORDER BY title COLLATE NOCASE",
                    (category,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM documents ORDER BY category, title COLLATE NOCASE"
                ).fetchall()
            return [self._row_to_doc(r) for r in rows]
        finally:
            conn.close()

    def get_chunks(self, doc_id: str) -> list[ChunkRecord]:
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY chunk_index",
                (doc_id,),
            ).fetchall()
            return [
                ChunkRecord(
                    chunk_id=r["chunk_id"],
                    doc_id=r["doc_id"],
                    chunk_index=int(r["chunk_index"]),
                    heading=r["heading"] or "",
                    content=r["content"],
                    token_count=int(r["token_count"] or 0),
                    char_count=int(r["char_count"] or 0),
                    content_hash=r["content_hash"] or "",
                )
                for r in rows
            ]
        finally:
            conn.close()

    def stats(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS doc_count,
                    COALESCE(SUM(chunk_count), 0) AS chunk_count,
                    COALESCE(SUM(token_count), 0) AS token_count,
                    COALESCE(SUM(char_count), 0) AS char_count
                FROM documents
                """
            ).fetchone()
            emb_row = conn.execute(
                "SELECT COUNT(*) AS emb_count, GROUP_CONCAT(DISTINCT model) AS models FROM chunk_embeddings"
            ).fetchone()
            cat_rows = conn.execute(
                """
                SELECT category, COUNT(*) AS docs, COALESCE(SUM(chunk_count), 0) AS chunks,
                       COALESCE(SUM(token_count), 0) AS tokens
                FROM documents
                GROUP BY category
                ORDER BY category
                """
            ).fetchall()
            db_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
            return {
                "document_count": int(row["doc_count"] or 0),
                "chunk_count": int(row["chunk_count"] or 0),
                "token_count": int(row["token_count"] or 0),
                "char_count": int(row["char_count"] or 0),
                "embedded_chunk_count": int(emb_row["emb_count"] or 0),
                "embedding_models": (emb_row["models"] or "").split(",") if emb_row["models"] else [],
                "db_size_bytes": db_bytes,
                "data_dir": str(self.cfg.paths.data_dir),
                "markdown_dir": str(self.cfg.paths.markdown_dir),
                "categories": [
                    {
                        "category": r["category"],
                        "documents": int(r["docs"]),
                        "chunks": int(r["chunks"]),
                        "tokens": int(r["tokens"]),
                    }
                    for r in cat_rows
                ],
            }
        finally:
            conn.close()

    def search_bm25(
        self,
        query: str,
        *,
        limit: int = 30,
        category: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        fts_q = sanitize_fts_query(query)
        if not fts_q:
            return []
        sql = [
            "SELECT f.chunk_id, bm25(chunks_fts, 0.0, 0.0, 3.0, 4.0, 1.5, 1.0) AS rank_score",
            "FROM chunks_fts f",
            "JOIN documents d ON d.doc_id = f.doc_id",
            "WHERE chunks_fts MATCH ?",
        ]
        params: list[Any] = [fts_q]
        if category:
            sql.append("AND d.category = ?")
            params.append(category)
        if doc_ids:
            placeholders = ",".join("?" for _ in doc_ids)
            sql.append(f"AND d.doc_id IN ({placeholders})")
            params.extend(doc_ids)
        sql.append("ORDER BY rank_score ASC LIMIT ?")
        params.append(limit)

        conn = self._connect()
        try:
            rows = conn.execute(" ".join(sql), params).fetchall()
            return [(r["chunk_id"], float(r["rank_score"])) for r in rows]
        finally:
            conn.close()

    def search_vector(
        self,
        query_vector: np.ndarray,
        model_name: str,
        *,
        limit: int = 30,
        category: str | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        sql = [
            "SELECT e.chunk_id, e.dim, e.vector",
            "FROM chunk_embeddings e",
            "JOIN chunks c ON c.chunk_id = e.chunk_id",
            "JOIN documents d ON d.doc_id = c.doc_id",
            "WHERE e.model = ?",
        ]
        params: list[Any] = [model_name]
        if category:
            sql.append("AND d.category = ?")
            params.append(category)
        if doc_ids:
            placeholders = ",".join("?" for _ in doc_ids)
            sql.append(f"AND d.doc_id IN ({placeholders})")
            params.extend(doc_ids)

        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0:
            return []
        q = q / q_norm

        conn = self._connect()
        try:
            rows = conn.execute(" ".join(sql), params).fetchall()
        finally:
            conn.close()

        if not rows:
            return []
        expected_dim = len(q)
        cids: list[str] = []
        vecs: list[np.ndarray] = []
        for r in rows:
            if int(r["dim"]) != expected_dim:
                continue
            v = np.frombuffer(r["vector"], dtype=np.float32)
            if v.shape[0] == expected_dim:
                cids.append(r["chunk_id"])
                vecs.append(v)
        if not vecs:
            return []

        mat = np.vstack(vecs)
        scores = mat @ q
        top_idx = np.argsort(scores)[::-1][:limit]
        return [(cids[int(i)], float(scores[int(i)])) for i in top_idx]

    def search_hybrid(
        self,
        query: str,
        *,
        top_k: int = 5,
        category: str | None = None,
        doc_ids: list[str] | None = None,
        mode: str = "hybrid",  # "hybrid" | "bm25" | "vector"
        embedding_provider: EmbeddingProvider | None = None,
    ) -> list[SearchHit]:
        """Search via FTS5 BM25, vector cosine, or RRF hybrid fusion."""
        rrf_k = self.cfg.retrieval.rrf_k
        bm25_hits: list[tuple[str, float]] = []
        vec_hits: list[tuple[str, float]] = []

        if mode in ("hybrid", "bm25"):
            bm25_hits = self.search_bm25(
                query,
                limit=self.cfg.retrieval.bm25_candidates,
                category=category,
                doc_ids=doc_ids,
            )

        if mode in ("hybrid", "vector") and embedding_provider is not None:
            q_mat = embedding_provider.embed_texts([query])
            if len(q_mat) > 0:
                vec_hits = self.search_vector(
                    q_mat[0],
                    embedding_provider.model_name,
                    limit=self.cfg.retrieval.vector_candidates,
                    category=category,
                    doc_ids=doc_ids,
                )

        bm25_rank = {cid: rank for rank, (cid, _) in enumerate(bm25_hits, start=1)}
        vec_rank = {cid: rank for rank, (cid, _) in enumerate(vec_hits, start=1)}
        candidate_ids = list(dict.fromkeys([*bm25_rank.keys(), *vec_rank.keys()]))
        if not candidate_ids:
            return []

        fused: list[tuple[str, float]] = []
        for cid in candidate_ids:
            score = 0.0
            if cid in bm25_rank:
                score += 1.0 / (rrf_k + bm25_rank[cid])
            if cid in vec_rank:
                score += 1.0 / (rrf_k + vec_rank[cid])
            fused.append((cid, score))
        fused.sort(key=lambda x: x[1], reverse=True)
        top_fused = fused[:top_k]

        placeholders = ",".join("?" for _ in top_fused)
        conn = self._connect()
        try:
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.doc_id, c.heading, c.content, c.token_count,
                       d.title, d.category, d.source_ref, d.markdown_path, d.license
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE c.chunk_id IN ({placeholders})
                """,
                [cid for cid, _ in top_fused],
            ).fetchall()
        finally:
            conn.close()

        row_map = {r["chunk_id"]: r for r in rows}
        hits: list[SearchHit] = []
        for cid, score in top_fused:
            r = row_map.get(cid)
            if not r:
                continue
            hits.append(
                SearchHit(
                    chunk_id=cid,
                    doc_id=r["doc_id"],
                    title=r["title"],
                    category=r["category"],
                    heading=r["heading"] or "",
                    content=r["content"],
                    token_count=int(r["token_count"] or 0),
                    score=round(score, 6),
                    bm25_rank=bm25_rank.get(cid),
                    vector_rank=vec_rank.get(cid),
                    source_ref=r["source_ref"] or "",
                    markdown_path=r["markdown_path"] or "",
                    license=r["license"] or "unknown",
                )
            )
        return hits


def build_context_packet(
    hits: list[SearchHit],
    token_budget: int = 2200,
) -> dict[str, Any]:
    """Pack top search hits into a numbered citation block bounded by token_budget."""
    selected: list[dict[str, Any]] = []
    blocks: list[str] = []
    used = 0

    for idx, hit in enumerate(hits, start=1):
        header = f"[{idx}] {hit.title}"
        if hit.heading and hit.heading != hit.title:
            header += f" — {hit.heading}"
        header += f" ({hit.category}, {hit.license})"
        block = f"{header}\n{hit.content.strip()}"
        bt = count_tokens(block) + 4
        if used + bt > token_budget and selected:
            continue
        if used + bt > token_budget and not selected:
            # Hard-trim the single best hit to fit within budget
            max_chars = max(400, (token_budget - 40) * 3)
            block = block[:max_chars].rstrip() + "\n...[truncated]"
            bt = count_tokens(block)
        blocks.append(block)
        used += bt
        selected.append({
            "citation": idx,
            "doc_id": hit.doc_id,
            "chunk_id": hit.chunk_id,
            "title": hit.title,
            "heading": hit.heading,
            "category": hit.category,
            "license": hit.license,
            "score": hit.score,
            "token_count": hit.token_count,
            "bm25_rank": hit.bm25_rank,
            "vector_rank": hit.vector_rank,
            "source_ref": hit.source_ref,
            "markdown_path": hit.markdown_path,
        })

    return {
        "context_text": "\n\n---\n\n".join(blocks),
        "tokens_used": used,
        "token_budget": token_budget,
        "citations": selected,
    }
