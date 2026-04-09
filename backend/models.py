"""
models.py — SQLAlchemy ORM models and Pydantic v2 validation schemas.

Design notes:
  - Embeddings are stored as pickled numpy arrays (LargeBinary) because SQLite
    does not have a native vector type. For Postgres, use pgvector extension.
  - Tags are stored as a JSON string, deserialized automatically by SQLAlchemy's
    JSON column type.
  - All Pydantic models use model_config = ConfigDict(from_attributes=True)
    (Pydantic v2 replacement for the v1 orm_mode = True flag).
  - TaskStatusResponse enables the frontend to poll /task_status/{task_id}
    for the result of a background processing job.
"""

import pickle
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Column, DateTime, Integer, JSON, LargeBinary, String, Text, func
from sqlalchemy.orm import Mapped, mapped_column

from backend.database import Base


# ═══════════════════════════════════════════════════════════════════════════════
# SQLAlchemy ORM Model
# ═══════════════════════════════════════════════════════════════════════════════

class Article(Base):
    """
    Represents a single educational article stored in the system.

    The `embedding` column stores the 384-dim float32 vector produced by
    all-MiniLM-L6-v2 as a binary blob. We use Python's pickle for
    serialization because numpy's own format (npy) requires file I/O.
    """
    __tablename__ = "articles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)

    # JSON-serialized list of tag strings, e.g. ["Machine Learning", "Neural Networks"]
    tags: Mapped[Optional[list]] = mapped_column(JSON, nullable=True, default=list)

    # Confidence scores per tag: {"Machine Learning": 0.91, "Neural Networks": 0.78}
    tag_scores: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True, default=dict)

    # Pickled numpy float32 array of shape (384,) — the sentence embedding
    embedding: Mapped[Optional[bytes]] = mapped_column(LargeBinary, nullable=True)

    # Original filename if uploaded via file, or "text_input" for direct paste
    source_file: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    # AI-generated 2-sentence executive summary of the content
    executive_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Auto-set on creation via server_default
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=func.now(), nullable=False
    )

    # ── Helper Methods ────────────────────────────────────────────────────────

    def set_embedding(self, vector: np.ndarray) -> None:
        """Serialize and store a numpy embedding vector."""
        self.embedding = pickle.dumps(vector.astype(np.float32))

    def get_embedding(self) -> Optional[np.ndarray]:
        """Deserialize and return the stored numpy embedding vector."""
        if self.embedding is None:
            return None
        return pickle.loads(self.embedding)

    def __repr__(self) -> str:
        return f"<Article id={self.id} title={self.title!r}>"


# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic Schemas — Request Validation
# ═══════════════════════════════════════════════════════════════════════════════

class TextTagRequest(BaseModel):
    """Request body for /get_tags — raw text to analyze."""
    text: str = Field(..., min_length=10, description="Educational content text to tag")
    title: Optional[str] = Field(None, description="Optional title for context")


class ArticleCreateRequest(BaseModel):
    """Request body for /upload_content — validated article data."""
    title: str = Field(..., min_length=1, max_length=512)
    content: str = Field(..., min_length=10)
    tags: List[str] = Field(default_factory=list)
    tag_scores: Dict[str, float] = Field(default_factory=dict)
    source_file: Optional[str] = Field(None)
    # If True, the endpoint returns a task_id immediately and processes asynchronously
    async_mode: bool = Field(True, description="Process in background (non-blocking)")


# ═══════════════════════════════════════════════════════════════════════════════
# Pydantic Schemas — Response Serialization
# ═══════════════════════════════════════════════════════════════════════════════

class TagResponse(BaseModel):
    """Response from /get_tags endpoint."""
    tags: List[str]
    confidence_scores: Dict[str, float]
    keybert_phrases: List[str]
    combined_tags: List[str]         # Final merged & ranked tag list
    executive_summary: Optional[str] = None  # AI-generated 2-sentence summary


class ArticleOut(BaseModel):
    """Serialized article for API responses. Excludes binary embedding blob."""
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    content: str
    tags: Optional[List[str]] = []
    tag_scores: Optional[Dict[str, float]] = {}
    executive_summary: Optional[str] = None
    source_file: Optional[str] = None
    created_at: datetime


class RecommendationItem(BaseModel):
    """A single recommended article with its similarity score."""
    model_config = ConfigDict(from_attributes=True)

    article: ArticleOut
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Cosine similarity [0, 1]")


class RecommendationResponse(BaseModel):
    """Response from /get_recommendations/{article_id}."""
    source_article_id: int
    recommendations: List[RecommendationItem]


class TagFrequency(BaseModel):
    """A single tag with its usage count."""
    tag: str
    count: int


class AnalyticsResponse(BaseModel):
    """Response from /analytics endpoint."""
    total_articles: int
    articles_with_embeddings: int
    total_unique_tags: int
    top_tags: List[TagFrequency]
    embedding_model: str
    zero_shot_model: str
    faiss_index_size: int


class PaginatedArticlesResponse(BaseModel):
    """Response from /articles endpoint."""
    total: int
    page: int
    page_size: int
    items: List[ArticleOut]


class DeleteResponse(BaseModel):
    """Confirmation response for DELETE /articles/{id}."""
    message: str
    deleted_id: int


# ═══════════════════════════════════════════════════════════════════════════════
# Background Task Schemas
# ═══════════════════════════════════════════════════════════════════════════════

class UploadAcceptedResponse(BaseModel):
    """
    Immediate response returned by POST /upload_content when async_mode=True.
    The frontend should poll GET /task_status/{task_id} until status == 'done'.
    """
    task_id: str = Field(..., description="UUID to poll for completion")
    status: str = Field("pending", description="Initial task status")
    message: str = Field("Content received. NLP processing started in background.")
    title_preview: str = Field("", description="First 60 chars of title for UI display")


class TaskStatusResponse(BaseModel):
    """
    Response from GET /task_status/{task_id}.
    When status == 'done', the `result` field contains the ArticleOut list.
    When status == 'failed', the `error` field contains the error message.
    """
    task_id: str
    status: str                          # pending | processing | done | failed
    created_at: str
    completed_at: Optional[str] = None
    result: Optional[List[ArticleOut]] = None  # Populated when status == 'done'
    error: Optional[str] = None          # Populated when status == 'failed'
    meta: Optional[Dict[str, Any]] = {}
