"""Configuration loading with environment-variable overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PathsConfig:
    root: Path
    data_dir: Path
    raw_dir: Path
    markdown_dir: Path
    staging_dir: Path
    manifest_path: Path
    db_path: Path
    catalog_path: Path

    def ensure_dirs(self) -> None:
        for path in (
            self.data_dir,
            self.raw_dir,
            self.markdown_dir,
            self.staging_dir,
            self.manifest_path.parent,
            self.db_path.parent,
            self.catalog_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass
class ConverterConfig:
    calibre_path: str | None = None
    cleanup_staging: bool = True
    max_upload_mb: int = 250
    keep_raw: bool = True


@dataclass
class FetcherConfig:
    timeout_seconds: int = 60
    max_download_mb: int = 250
    max_retries: int = 3
    user_agent: str = "LocalRAGLibrary/1.0 (+personal local knowledge base)"
    default_crawl_max_pages: int = 40
    default_crawl_delay_seconds: float = 0.4


@dataclass
class ChunkingConfig:
    target_tokens: int = 400
    max_tokens: int = 550
    min_tokens: int = 80
    overlap_tokens: int = 60
    include_breadcrumb: bool = True


@dataclass
class EmbeddingsConfig:
    provider: str = "auto"  # "auto" | "fastembed" | "ollama" | "none"
    fastembed_model: str = "BAAI/bge-small-en-v1.5"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "nomic-embed-text"
    batch_size: int = 32


@dataclass
class RetrievalConfig:
    default_top_k: int = 5
    rrf_k: int = 60
    bm25_candidates: int = 30
    vector_candidates: int = 30
    default_context_token_budget: int = 2200


@dataclass
class LLMConfig:
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_default_model: str = "llama3.2:3b"


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765


@dataclass
class MCPConfig:
    enabled: bool = True
    allowed_hosts: list[str] = field(
        default_factory=lambda: [
            "127.0.0.1", "127.0.0.1:*", "localhost", "localhost:*",
            "[::1]", "[::1]:*",
        ]
    )
    bearer_token_env: str = "MCP_BEARER_TOKEN"
    max_read_chunks: int = 10
    local_api_url: str = "http://127.0.0.1:8765"


@dataclass
class GeminiAPIConfig:
    api_key_env: str = "GEMINI_API_KEY"
    default_model: str = "gemini-2.5-pro"
    available_models: list[str] = field(default_factory=lambda: ["gemini-2.5-pro", "gemini-2.5-flash"])
    max_tool_calls: int = 5
    cloud_exclude_categories: list[str] = field(default_factory=lambda: ["custom"])
    temperature: float = 0.2


@dataclass
class LibraryConfig:
    paths: PathsConfig
    converter: ConverterConfig = field(default_factory=ConverterConfig)
    fetcher: FetcherConfig = field(default_factory=FetcherConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    mcp: MCPConfig = field(default_factory=MCPConfig)
    gemini_api: GeminiAPIConfig = field(default_factory=GeminiAPIConfig)


def _resolve_path(base: Path, raw_value: str | Path) -> Path:
    p = Path(raw_value)
    return p if p.is_absolute() else (base / p).resolve()


def _merge_dataclass(cls: type, data: dict[str, Any] | None):
    if not data:
        return cls()
    valid = {f for f in cls.__dataclass_fields__}
    return cls(**{k: v for k, v in data.items() if k in valid})


def _load_dotenv_if_present(root: Path) -> None:
    """Populate unset os.environ values from <root>/.env (simple KEY=VALUE parser)."""
    env_file = root / ".env"
    if not env_file.exists():
        return
    try:
        for raw_line in env_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except Exception:
        pass


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(config_path: str | Path | None = None, root: str | Path | None = None) -> LibraryConfig:
    """Load config.yaml (deep-merged with optional gitignored config.local.yaml) and env overrides."""
    env_root = os.environ.get("LIBRARY_ROOT")
    resolved_root = Path(root or env_root or DEFAULT_ROOT).resolve()
    _load_dotenv_if_present(resolved_root)

    env_cfg = os.environ.get("LIBRARY_CONFIG")
    cfg_file = Path(config_path or env_cfg or (resolved_root / "config.yaml")).resolve()

    raw: dict[str, Any] = {}
    if cfg_file.exists():
        loaded = yaml.safe_load(cfg_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    local_cfg_file = resolved_root / "config.local.yaml"
    if local_cfg_file.exists():
        local_loaded = yaml.safe_load(local_cfg_file.read_text(encoding="utf-8"))
        if isinstance(local_loaded, dict):
            raw = _deep_merge(raw, local_loaded)

    p_raw = raw.get("paths", {}) or {}
    env_data_dir = os.environ.get("LIBRARY_DATA_DIR")
    data_dir = _resolve_path(resolved_root, env_data_dir or p_raw.get("data_dir", "data"))

    def _data_sub(key: str, default_name: str) -> Path:
        if env_data_dir:
            return (data_dir / default_name).resolve()
        return _resolve_path(resolved_root, p_raw.get(key, f"data/{default_name}"))

    paths = PathsConfig(
        root=resolved_root,
        data_dir=data_dir,
        raw_dir=_data_sub("raw_dir", "raw"),
        markdown_dir=_data_sub("markdown_dir", "markdown"),
        staging_dir=_data_sub("staging_dir", "staging"),
        manifest_path=_data_sub("manifest_path", "manifest.json"),
        db_path=_data_sub("db_path", "rag.sqlite"),
        catalog_path=_resolve_path(resolved_root, p_raw.get("catalog_path", "catalog/sources.yaml")),
    )

    cfg = LibraryConfig(
        paths=paths,
        converter=_merge_dataclass(ConverterConfig, raw.get("converter")),
        fetcher=_merge_dataclass(FetcherConfig, raw.get("fetcher")),
        chunking=_merge_dataclass(ChunkingConfig, raw.get("chunking")),
        embeddings=_merge_dataclass(EmbeddingsConfig, raw.get("embeddings")),
        retrieval=_merge_dataclass(RetrievalConfig, raw.get("retrieval")),
        llm=_merge_dataclass(LLMConfig, raw.get("llm")),
        server=_merge_dataclass(ServerConfig, raw.get("server")),
        mcp=_merge_dataclass(MCPConfig, raw.get("mcp")),
        gemini_api=_merge_dataclass(GeminiAPIConfig, raw.get("gemini_api")),
    )
    env_hosts = os.environ.get("MCP_ALLOWED_HOSTS", "").strip()
    if env_hosts:
        cfg.mcp.allowed_hosts = [h.strip() for h in env_hosts.split(",") if h.strip()]
    return cfg
