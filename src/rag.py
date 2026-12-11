"""Policy retrieval (RAG) module for the Care Policy Handbook."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICIES_PATH = PROJECT_ROOT / "data" / "raw" / "policies.md"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
STORE_META_PATH = PROCESSED_DIR / "policy_store.json"
STORE_VECTORS_PATH = PROCESSED_DIR / "policy_vectors.npy"

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIM = 384

_MODEL: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    """Return a cached SentenceTransformer instance for all-MiniLM-L6-v2."""
    global _MODEL
    if _MODEL is None:
        _MODEL = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _MODEL


def read_policies(path: Path = POLICIES_PATH) -> str:
    """Read the raw policy handbook markdown."""
    return Path(path).read_text(encoding="utf-8")


def chunk_by_section(text: str) -> list[dict[str, str]]:
    """Split handbook into 12 policy section chunks (P01..P12), keeping IDs."""
    parts = re.split(r"(?m)(?=^## P\d+\b)", text.strip())
    chunks: list[dict[str, str]] = []
    for part in parts:
        part = part.strip()
        match = re.match(r"^## (P\d+)\b", part)
        if not match:
            continue
        chunks.append({"chunk_id": match.group(1), "text": part})
    if len(chunks) != 12:
        raise ValueError(f"Expected 12 policy chunks, got {len(chunks)}")
    return chunks


def _section_spans(text: str) -> list[tuple[str, int, int]]:
    """Return (policy_id, start, end) character spans for each P01..P12 section."""
    matches = list(re.finditer(r"(?m)^## (P\d+)\b", text))
    spans: list[tuple[str, int, int]] = []
    for idx, m in enumerate(matches):
        start = m.start()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        spans.append((m.group(1), start, end))
    return spans


def chunk_fixed_size(text: str, chunk_size: int = 200) -> list[dict[str, Any]]:
    """Cut the whole handbook text into fixed-size character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    spans = _section_spans(text)
    chunks: list[dict[str, Any]] = []
    for i, start in enumerate(range(0, len(text), chunk_size)):
        end = min(start + chunk_size, len(text))
        chunk_text = text[start:end]
        overlapping_ids = [
            pid for pid, s_start, s_end in spans if start < s_end and end > s_start
        ]
        chunks.append(
            {
                "chunk_id": f"F{i:02d}",
                "text": chunk_text,
                "start": start,
                "end": end,
                "policy_ids": overlapping_ids,
            }
        )
    return chunks


def embed_texts(texts: list[str]) -> np.ndarray:
    """Embed a list of strings with all-MiniLM-L6-v2 and assert 384 columns."""
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    model = get_embedding_model()
    vectors = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    vectors = np.asarray(vectors, dtype=np.float32)
    assert vectors.ndim == 2 and vectors.shape[1] == EMBEDDING_DIM, (
        f"Expected shape (N, {EMBEDDING_DIM}), got {vectors.shape}"
    )
    return vectors


def cosine_sim(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    """Compute cosine similarity manually using dot product and vector magnitudes."""
    va = np.asarray(a, dtype=np.float64).ravel()
    vb = np.asarray(b, dtype=np.float64).ravel()
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (norm_a * norm_b))


def verify_cosine_sim(
    vectors_a: np.ndarray,
    vectors_b: np.ndarray,
    min_pairs: int = 20,
    tol: float = 1e-6,
) -> float:
    """Verify manual cosine_sim matches sklearn within tol on >= min_pairs pairs."""
    pairs = [
        (vectors_a[i], vectors_b[j])
        for i in range(len(vectors_a))
        for j in range(len(vectors_b))
    ]
    if len(pairs) < min_pairs:
        raise ValueError(f"Need at least {min_pairs} pairs, got {len(pairs)}")
    max_diff = 0.0
    for va, vb in pairs:
        manual = cosine_sim(va, vb)
        sk = float(sklearn_cosine_similarity(va.reshape(1, -1), vb.reshape(1, -1))[0, 0])
        diff = abs(manual - sk)
        if diff > max_diff:
            max_diff = diff
        assert diff <= tol, f"cosine_sim diff {diff} exceeds tolerance {tol}"
    return max_diff


def build_store(chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Embed chunks into an in-memory store dict."""
    vectors = embed_texts([c["text"] for c in chunks])
    return {"chunks": chunks, "vectors": vectors}


def save_store(
    store: dict[str, Any],
    meta_path: Path = STORE_META_PATH,
    vectors_path: Path = STORE_VECTORS_PATH,
) -> None:
    """Persist chunk metadata (JSON) and embeddings (NPY) to data/processed/."""
    meta_path = Path(meta_path)
    vectors_path = Path(vectors_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(
        json.dumps(store["chunks"], indent=2, ensure_ascii=False), encoding="utf-8"
    )
    np.save(vectors_path, store["vectors"])


def build_and_save_store(
    policies_path: Path = POLICIES_PATH,
    meta_path: Path = STORE_META_PATH,
    vectors_path: Path = STORE_VECTORS_PATH,
) -> dict[str, Any]:
    """Chunk policies by section, embed, verify cosine_sim, and persist store."""
    text = read_policies(policies_path)
    chunks = chunk_by_section(text)
    store = build_store(chunks)
    verify_cosine_sim(store["vectors"], store["vectors"], min_pairs=20, tol=1e-6)
    save_store(store, meta_path=meta_path, vectors_path=vectors_path)
    return store


_DEFAULT_STORE: dict[str, Any] | None = None


def load_store(
    meta_path: Path = STORE_META_PATH,
    vectors_path: Path = STORE_VECTORS_PATH,
) -> dict[str, Any]:
    """Load persisted policy store, caching the default store in memory."""
    global _DEFAULT_STORE
    meta_path = Path(meta_path)
    vectors_path = Path(vectors_path)
    is_default = meta_path == STORE_META_PATH and vectors_path == STORE_VECTORS_PATH
    if is_default and _DEFAULT_STORE is not None:
        return _DEFAULT_STORE
    if not meta_path.exists() or not vectors_path.exists():
        store = build_and_save_store(meta_path=meta_path, vectors_path=vectors_path)
        if is_default:
            _DEFAULT_STORE = store
        return store
    chunks = json.loads(meta_path.read_text(encoding="utf-8"))
    vectors = np.load(vectors_path)
    assert vectors.ndim == 2 and vectors.shape[1] == EMBEDDING_DIM
    store = {"chunks": chunks, "vectors": vectors}
    if is_default:
        _DEFAULT_STORE = store
    return store


def retrieve(
    query: str,
    k: int = 3,
    store: dict[str, Any] | None = None,
) -> list[tuple[str, str, float]]:
    """Embed query, score chunks with cosine_sim, and return top-k descending."""
    if store is None:
        store = load_store()
    query_vec = embed_texts([query])[0]
    scored: list[tuple[str, str, float]] = []
    for chunk, vec in zip(store["chunks"], store["vectors"]):
        score = cosine_sim(query_vec, vec)
        scored.append((chunk["chunk_id"], chunk["text"], score))
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:k]


def _content_tokens(text: str) -> set[str]:
    """Lowercase, tokenize alphanumerics, and remove English stop words."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {tok for tok in tokens if tok not in ENGLISH_STOP_WORDS}


def retrieve_keyword(
    query: str,
    chunks: list[dict[str, Any]] | None = None,
    k: int = 3,
) -> list[tuple[str, str, float]]:
    """Keyword baseline: score each chunk by count of query content words present."""
    if chunks is None:
        chunks = load_store()["chunks"]
    q_tokens = _content_tokens(query)
    scored: list[tuple[str, str, float]] = []
    for chunk in chunks:
        c_tokens = _content_tokens(chunk["text"])
        overlap = float(len(q_tokens & c_tokens))
        scored.append((chunk["chunk_id"], chunk["text"], overlap))
    scored.sort(key=lambda item: item[2], reverse=True)
    return scored[:k]


if __name__ == "__main__":
    section_store = build_and_save_store()
    fixed_chunks = chunk_fixed_size(read_policies(), chunk_size=200)
    fixed_store = build_store(fixed_chunks)
    max_diff = verify_cosine_sim(
        section_store["vectors"], section_store["vectors"], min_pairs=20
    )
    print(f"Section chunks: {len(section_store['chunks'])}, shape={section_store['vectors'].shape}")
    print(f"Fixed chunks: {len(fixed_store['chunks'])}, shape={fixed_store['vectors'].shape}")
    print(f"Max cosine_sim diff vs sklearn: {max_diff:.2e}")
