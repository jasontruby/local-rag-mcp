"""Pluggable local embedding providers (FastEmbed ONNX -> Ollama -> graceful BM25-only)."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import requests

from .config import EmbeddingsConfig


class EmbeddingProvider(Protocol):
    name: str
    model_name: str

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return float32 L2-normalized matrix of shape (len(texts), dim)."""
        ...


class FastEmbedProvider:
    name = "fastembed"

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding  # type: ignore[import-not-found]

        self.model_name = f"fastembed:{model_name}"
        self._model = TextEmbedding(model_name=model_name)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        vecs = list(self._model.embed(texts))
        mat = np.asarray(vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


class OllamaEmbedProvider:
    name = "ollama"

    def __init__(self, base_url: str, model_name: str, batch_size: int = 32) -> None:
        self.base_url = base_url.rstrip("/")
        self.raw_model = model_name
        self.model_name = f"ollama:{model_name}"
        self.batch_size = batch_size

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        all_vecs: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            resp = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": self.raw_model, "input": batch},
                timeout=120,
            )
            if resp.status_code == 404:
                # Fallback to legacy /api/embeddings endpoint
                for txt in batch:
                    r2 = requests.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.raw_model, "prompt": txt},
                        timeout=60,
                    )
                    r2.raise_for_status()
                    all_vecs.append(r2.json()["embedding"])
            else:
                resp.raise_for_status()
                all_vecs.extend(resp.json()["embeddings"])
        mat = np.asarray(all_vecs, dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms


def _ollama_has_model(base_url: str, model_name: str) -> bool:
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=1.5)
        if resp.status_code != 200:
            return False
        models = resp.json().get("models", [])
        target = model_name.split(":")[0]
        for m in models:
            name = str(m.get("name", ""))
            if name == model_name or name.split(":")[0] == target:
                return True
        return False
    except Exception:
        return False


def get_embedding_provider(cfg: EmbeddingsConfig) -> tuple[EmbeddingProvider | None, str]:
    """Resolve the active embedding provider with a clear status description."""
    pref = (cfg.provider or "auto").lower().strip()
    if pref == "none":
        return None, "disabled (BM25 full-text mode)"

    if pref in ("fastembed", "auto"):
        try:
            import fastembed  # noqa: F401  # type: ignore[import-not-found]

            provider = FastEmbedProvider(cfg.fastembed_model)
            return provider, f"fastembed ({cfg.fastembed_model})"
        except ImportError:
            if pref == "fastembed":
                return None, "fastembed requested but not installed (BM25 fallback)"
        except Exception as exc:
            if pref == "fastembed":
                return None, f"fastembed failed ({exc}); BM25 fallback"

    if pref in ("ollama", "auto"):
        if _ollama_has_model(cfg.ollama_url, cfg.ollama_model):
            return (
                OllamaEmbedProvider(cfg.ollama_url, cfg.ollama_model, batch_size=cfg.batch_size),
                f"ollama ({cfg.ollama_model})",
            )
        if pref == "ollama":
            return None, f"ollama model '{cfg.ollama_model}' not reachable at {cfg.ollama_url} (BM25 fallback)"

    return None, "no local embedding provider active (BM25 full-text mode)"


def probe_embedding_status(cfg: EmbeddingsConfig) -> dict:
    """Fast non-loading status probe for the UI/CLI."""
    pref = (cfg.provider or "auto").lower().strip()
    fastembed_installed = False
    try:
        import importlib.util

        fastembed_installed = importlib.util.find_spec("fastembed") is not None
    except Exception:
        pass
    ollama_ready = _ollama_has_model(cfg.ollama_url, cfg.ollama_model)
    active = "none"
    if pref == "fastembed" and fastembed_installed:
        active = f"fastembed:{cfg.fastembed_model}"
    elif pref == "ollama" and ollama_ready:
        active = f"ollama:{cfg.ollama_model}"
    elif pref == "auto":
        if fastembed_installed:
            active = f"fastembed:{cfg.fastembed_model}"
        elif ollama_ready:
            active = f"ollama:{cfg.ollama_model}"
    return {
        "configured": pref,
        "active": active,
        "fastembed_installed": fastembed_installed,
        "fastembed_model": cfg.fastembed_model,
        "ollama_ready": ollama_ready,
        "ollama_model": cfg.ollama_model,
    }
