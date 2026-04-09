"""
faiss_index.py — FAISS vector index management with persistence.

Design: IndexFlatIP (Inner Product) is used because:
  1. All embeddings from SentenceTransformer are L2-normalized at encode time.
  2. After L2 normalization: inner_product(a, b) == cosine_similarity(a, b)
  3. IndexFlatIP performs exact brute-force search — no approximation error.
     (Use IndexIVFFlat + nlist for >100K articles for ANN approximation speed)

Architecture:
  - The FAISS index stores raw float32 vectors indexed by position (0, 1, 2, ...).
  - A separate JSON ID map translates position → SQLite article.id
  - On startup, the index is loaded from disk (or rebuilt from DB if stale).
  - New articles are incrementally added without full rebuild.
  - Deletions trigger a full rebuild (FAISS IndexFlatIP doesn't support removal).
"""

import json
import logging
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.config import (
    EMBEDDING_DIM,
    FAISS_ID_MAP_PATH,
    FAISS_INDEX_PATH,
    TOP_K_RECOMMENDATIONS,
)

logger = logging.getLogger(__name__)

# ─── Singleton Index + ID Map ─────────────────────────────────────────────────
_faiss_index = None           # faiss.IndexFlatIP instance
_id_map: List[int] = []       # position i → article.id


# ═══════════════════════════════════════════════════════════════════════════════
# Index Initialization
# ═══════════════════════════════════════════════════════════════════════════════

def _create_empty_index():
    """Create a fresh empty FAISS IndexFlatIP of the correct dimensionality."""
    import faiss
    return faiss.IndexFlatIP(EMBEDDING_DIM)


def load_or_create_index() -> None:
    """
    Load the persisted FAISS index and ID map from disk.
    If no saved index exists, create an empty one ready to receive vectors.
    Called once at application startup.
    """
    global _faiss_index, _id_map

    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_ID_MAP_PATH):
        try:
            import faiss
            _faiss_index = faiss.read_index(FAISS_INDEX_PATH)
            with open(FAISS_ID_MAP_PATH, "r") as f:
                _id_map = json.load(f)
            logger.info(
                f"FAISS index loaded: {_faiss_index.ntotal} vectors, "
                f"{len(_id_map)} ID mappings."
            )
            return
        except Exception as e:
            logger.warning(f"Failed to load FAISS index from disk: {e}. Rebuilding...")

    _faiss_index = _create_empty_index()
    _id_map = []
    logger.info("Fresh FAISS index created.")


def save_index() -> None:
    """Persist the FAISS index and ID map to disk for restart survival."""
    global _faiss_index, _id_map
    if _faiss_index is None:
        return
    try:
        import faiss
        faiss.write_index(_faiss_index, FAISS_INDEX_PATH)
        with open(FAISS_ID_MAP_PATH, "w") as f:
            json.dump(_id_map, f)
        logger.debug(f"FAISS index saved: {_faiss_index.ntotal} vectors.")
    except Exception as e:
        logger.error(f"Failed to save FAISS index: {e}")


# ═══════════════════════════════════════════════════════════════════════════════
# Building the Index from Database
# ═══════════════════════════════════════════════════════════════════════════════

def rebuild_index_from_db(db_session) -> None:
    """
    Full rebuild of the FAISS index from all articles in the database.

    This is called:
      1. At startup when no persisted index exists.
      2. After a DELETE operation (FAISS doesn't support vector removal).

    Process:
      1. Query all articles that have non-null embeddings.
      2. Deserialize each embedding from binary blob → numpy float32 array.
      3. Stack into a (N, 384) matrix and add to a fresh IndexFlatIP.
      4. Save to disk.

    Args:
        db_session: SQLAlchemy DB session (passed by the caller)
    """
    global _faiss_index, _id_map

    from backend.models import Article

    articles = db_session.query(Article).filter(Article.embedding.isnot(None)).all()

    if not articles:
        logger.info("No articles with embeddings found. Index remains empty.")
        _faiss_index = _create_empty_index()
        _id_map = []
        save_index()
        return

    # Deserialize embeddings → (N, 384) float32 matrix
    embeddings_list = []
    article_ids = []
    for article in articles:
        vec = article.get_embedding()
        if vec is not None:
            embeddings_list.append(vec)
            article_ids.append(article.id)

    embeddings_matrix = np.stack(embeddings_list, axis=0).astype(np.float32)

    # Build fresh index
    _faiss_index = _create_empty_index()
    _id_map = []
    _faiss_index.add(embeddings_matrix)
    _id_map = article_ids

    save_index()
    logger.info(f"FAISS index rebuilt with {len(article_ids)} articles.")


# ═══════════════════════════════════════════════════════════════════════════════
# Incremental Update
# ═══════════════════════════════════════════════════════════════════════════════

def add_to_index(embedding: np.ndarray, article_id: int) -> None:
    """
    Add a single new embedding vector to the FAISS index.

    The vector is appended at position len(_id_map), and _id_map is extended
    to record the article_id at that position. Saves to disk after update.

    Args:
        embedding: float32 numpy array of shape (384,)
        article_id: The SQLite article.id for this vector
    """
    global _faiss_index, _id_map

    if _faiss_index is None:
        load_or_create_index()

    # FAISS expects a 2D matrix even for a single vector — reshape (384,) → (1, 384)
    vec = embedding.reshape(1, -1).astype(np.float32)
    _faiss_index.add(vec)
    _id_map.append(article_id)
    save_index()
    logger.debug(f"Article {article_id} added to FAISS. Total: {_faiss_index.ntotal}")


# ═══════════════════════════════════════════════════════════════════════════════
# Querying
# ═══════════════════════════════════════════════════════════════════════════════

def query_similar(
    query_vector: np.ndarray,
    k: int = TOP_K_RECOMMENDATIONS,
    exclude_id: Optional[int] = None,
) -> List[Tuple[int, float]]:
    """
    Find the top-k most similar articles to a query embedding vector.

    Math:
        Given query q and stored vectors {v_i} (all L2-normalized):
        score_i = q · v_i = cosine_similarity(q, v_i) ∈ [-1, 1]
        FAISS returns indices sorted by descending score.

    Args:
        query_vector: float32 numpy array of shape (384,) — L2 normalized
        k: Number of results to return
        exclude_id: article.id to exclude (the source article itself)

    Returns:
        List of (article_id, similarity_score) tuples, sorted by score desc
    """
    global _faiss_index, _id_map

    if _faiss_index is None or _faiss_index.ntotal == 0:
        return []

    # Request more results than needed so we can filter out the source article
    search_k = min(k + 5, _faiss_index.ntotal)

    # Reshape query to (1, 384) for FAISS
    q = query_vector.reshape(1, -1).astype(np.float32)

    # D = distances (inner products), I = indices in the FAISS index
    distances, indices = _faiss_index.search(q, search_k)

    results: List[Tuple[int, float]] = []
    for faiss_idx, score in zip(indices[0], distances[0]):
        if faiss_idx == -1:
            # FAISS returns -1 for padded results when ntotal < k
            continue

        article_id = _id_map[faiss_idx]

        # Skip the source article so we don't recommend a paper to itself
        if exclude_id is not None and article_id == exclude_id:
            continue

        # Clamp score to [0, 1] for display (inner product can exceed 1 due to float precision)
        clamped_score = float(min(max(score, 0.0), 1.0))
        results.append((article_id, clamped_score))

        if len(results) >= k:
            break

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# Utility
# ═══════════════════════════════════════════════════════════════════════════════

def get_index_size() -> int:
    """Return the number of vectors currently in the FAISS index."""
    if _faiss_index is None:
        return 0
    return _faiss_index.ntotal


def get_id_map() -> List[int]:
    """Return a copy of the current article ID mapping list."""
    return list(_id_map)
