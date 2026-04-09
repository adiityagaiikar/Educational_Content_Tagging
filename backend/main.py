"""
main.py — FastAPI application entry point.

NEW FEATURES in this version:
  - Background task processing: POST /upload_content returns a task_id immediately
    and processes NLP + FAISS indexing asynchronously via FastAPI BackgroundTasks.
  - GET /task_status/{task_id}: Poll endpoint for the Streamlit frontend to check
    completion status and retrieve results.
  - Integration with task_store.py for thread-safe state tracking.

Startup sequence (lifespan):
  1. init_db()             → Create SQLite tables (incl. executive_summary column)
  2. preload_all_models()  → Warm up all 4 NLP models
  3. load_or_create_index() → Load persisted FAISS index or create fresh one
  4. rebuild_index_from_db() → Sync FAISS with DB if index was freshly created

Endpoints:
  POST   /upload_content              → Accepts article, returns task_id, queues NLP
  GET    /task_status/{task_id}       → Poll for background task completion
  POST   /get_tags                    → Tag raw text (synchronous preview)
  POST   /upload_file                 → Upload .txt/.csv with background processing
  GET    /get_recommendations/{id}    → FAISS cosine similarity search
  GET    /analytics                   → Tag stats, model info, index size
  GET    /articles                    → Paginated article list
  GET    /articles/{id}               → Single article by ID
  DELETE /articles/{id}               → Remove article, rebuild FAISS index
  GET    /health                      → Health check
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional, Union

import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session

from backend.config import (
    BACKEND_HOST,
    BACKEND_PORT,
    CSV_CONTENT_COLS,
    CSV_TITLE_COLS,
    EMBEDDING_MODEL,
    FRONTEND_URL,
    TOP_K_RECOMMENDATIONS,
    ZERO_SHOT_MODEL,
)
from backend.database import SessionLocal, get_db, init_db
from backend.faiss_index import (
    add_to_index,
    get_index_size,
    load_or_create_index,
    query_similar,
    rebuild_index_from_db,
)
from backend.models import (
    AnalyticsResponse,
    Article,
    ArticleCreateRequest,
    ArticleOut,
    DeleteResponse,
    PaginatedArticlesResponse,
    RecommendationItem,
    RecommendationResponse,
    TagFrequency,
    TagResponse,
    TaskStatusResponse,
    TextTagRequest,
    UploadAcceptedResponse,
)
from backend.nlp_engine import analyze_content, preload_all_models
from backend.task_store import TaskStatus, task_store

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# FastAPI Lifespan (Startup + Shutdown)
# ═══════════════════════════════════════════════════════════════════════════════

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager — runs startup logic before yielding,
    then shutdown logic after the yield completes.
    """
    logger.info("═══ Starting up Enterprise Content Tagging Engine ═══")

    # 1. Initialize database tables
    logger.info("Step 1/3: Initializing database schema...")
    init_db()

    # 2. Pre-warm all NLP models (avoids cold-start on first request)
    logger.info("Step 2/3: Loading NLP models (may take ~60s on first run)...")
    preload_all_models()

    # 3. Load or rebuild FAISS index
    logger.info("Step 3/3: Loading FAISS vector index...")
    load_or_create_index()

    if get_index_size() == 0:
        logger.info("FAISS index empty — rebuilding from database...")
        with SessionLocal() as session:
            rebuild_index_from_db(session)

    logger.info(f"═══ Startup complete. FAISS index: {get_index_size()} vectors ═══")
    yield
    logger.info("═══ Shutting down gracefully ═══")


# ═══════════════════════════════════════════════════════════════════════════════
# App Initialization
# ═══════════════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Enterprise Content Tagging & Recommendation Engine",
    description=(
        "NLP-powered API for intelligent tagging, AI summarization, and semantic "
        "recommendation of educational content. Uses sentence-transformers, "
        "DistilBART, KeyBERT, and FAISS."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ─── CORS Middleware ───────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:8501", "http://127.0.0.1:8501"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════════════
# Background Task Worker Functions
# ═══════════════════════════════════════════════════════════════════════════════

def _process_article_background(
    task_id: str,
    title: str,
    content: str,
    tags: list,
    tag_scores: dict,
    source_file: str,
) -> None:
    """
    Background worker: runs the full NLP pipeline and persists the article.

    This function is called by FastAPI's BackgroundTasks scheduler in a
    thread-pool worker, so it runs concurrently with the FastAPI event loop
    without blocking any incoming requests.

    Lifecycle:
      PENDING → PROCESSING → DONE (with ArticleOut result)
                           → FAILED (with error message)

    Args:
        task_id: UUID registered in task_store (for status updates)
        title: Article title
        content: Article body text
        tags: User-confirmed tags (may be empty — triggers NLP tagging)
        tag_scores: Corresponding confidence scores
        source_file: Source identifier ("text_input" or filename)
    """
    task_store.set_processing(task_id)
    logger.info(f"[Task {task_id[:8]}] Background NLP processing started for: {title!r}")

    try:
        # Run the full NLP pipeline: embed + zero-shot + keybert + summarize
        result = analyze_content(title=title, content=content, generate_summary=True)
        embedding = result["embedding"]

        # Use user-confirmed tags if provided; otherwise use NLP-generated ones
        final_tags = tags if tags else result["combined_tags"]
        final_scores = tag_scores if tag_scores else result["tag_scores"]
        executive_summary = result["executive_summary"]

        # Persist to SQLite — use a fresh session (not the request's session)
        with SessionLocal() as db:
            article = Article(
                title=title,
                content=content,
                tags=final_tags,
                tag_scores=final_scores,
                executive_summary=executive_summary,
                source_file=source_file or "text_input",
            )
            article.set_embedding(embedding)
            db.add(article)
            db.commit()
            db.refresh(article)

            # Incrementally add to FAISS — no full rebuild needed
            add_to_index(embedding, article.id)

            article_out = ArticleOut.model_validate(article)

        logger.info(f"[Task {task_id[:8]}] Saved article id={article.id}: {title!r}")
        task_store.set_done(task_id, result=[article_out.model_dump()])

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {str(exc)}"
        logger.error(f"[Task {task_id[:8]}] Background processing failed: {error_msg}", exc_info=True)
        task_store.set_failed(task_id, error=error_msg)


def _process_file_background(
    task_id: str,
    raw_articles: list,
    filename: str,
) -> None:
    """
    Background worker: processes a batch of articles from a file upload.

    Args:
        task_id: UUID registered in task_store
        raw_articles: List of {"title": str, "content": str} dicts
        filename: Original uploaded filename
    """
    task_store.set_processing(task_id)
    logger.info(f"[Task {task_id[:8]}] Processing {len(raw_articles)} articles from {filename!r}")

    saved_articles = []
    errors = []

    try:
        with SessionLocal() as db:
            for idx, raw in enumerate(raw_articles):
                try:
                    result = analyze_content(
                        title=raw["title"],
                        content=raw["content"],
                        generate_summary=True,
                    )
                    article = Article(
                        title=raw["title"],
                        content=raw["content"],
                        tags=result["combined_tags"],
                        tag_scores=result["tag_scores"],
                        executive_summary=result["executive_summary"],
                        source_file=filename,
                    )
                    article.set_embedding(result["embedding"])
                    db.add(article)
                    db.flush()
                    add_to_index(result["embedding"], article.id)
                    saved_articles.append(ArticleOut.model_validate(article).model_dump())
                    logger.info(f"[Task {task_id[:8]}] Processed {idx + 1}/{len(raw_articles)}")
                except Exception as row_err:
                    errors.append(f"Row {idx}: {str(row_err)}")
                    logger.warning(f"[Task {task_id[:8]}] Row {idx} failed: {row_err}")

            db.commit()

        if errors and not saved_articles:
            task_store.set_failed(task_id, error="; ".join(errors))
        else:
            task_store.set_done(task_id, result=saved_articles)
            logger.info(f"[Task {task_id[:8]}] File batch complete: {len(saved_articles)} saved.")

    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {str(exc)}"
        logger.error(f"[Task {task_id[:8]}] File batch failed: {error_msg}", exc_info=True)
        task_store.set_failed(task_id, error=error_msg)


# ═══════════════════════════════════════════════════════════════════════════════
# Utility Functions
# ═══════════════════════════════════════════════════════════════════════════════

def _find_csv_column(df: pd.DataFrame, candidates: list) -> Optional[str]:
    """Find the first matching column name (case-insensitive) in a DataFrame."""
    col_lower = {c.lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in col_lower:
            return col_lower[candidate.lower()]
    return None


def _parse_csv_to_articles(content_bytes: bytes) -> list:
    """
    Parse a CSV file bytes into a list of {title, content} dicts.
    Raises ValueError if required columns are not found.
    """
    import io
    df = pd.read_csv(io.BytesIO(content_bytes))

    content_col = _find_csv_column(df, CSV_CONTENT_COLS)
    if content_col is None:
        raise ValueError(
            f"CSV must have a content column. Expected one of: {CSV_CONTENT_COLS}. "
            f"Found: {list(df.columns)}"
        )

    title_col = _find_csv_column(df, CSV_TITLE_COLS)

    articles = []
    for idx, row in df.iterrows():
        content = str(row[content_col]).strip()
        if not content or content == "nan":
            continue
        title = str(row[title_col]).strip() if title_col else f"Article {idx + 1}"
        articles.append({"title": title, "content": content})

    return articles


# ═══════════════════════════════════════════════════════════════════════════════
# Endpoints
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/health", tags=["System"])
async def health_check():
    """Returns API health status, FAISS index size, and model info."""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "faiss_index_size": get_index_size(),
        "embedding_model": EMBEDDING_MODEL,
        "pending_tasks": sum(
            1 for t in task_store.get_all()
            if t.get("status") == TaskStatus.PENDING
        ),
        "processing_tasks": sum(
            1 for t in task_store.get_all()
            if t.get("status") == TaskStatus.PROCESSING
        ),
    }


# ─── POST /get_tags ────────────────────────────────────────────────────────────

@app.post("/get_tags", response_model=TagResponse, tags=["NLP"])
async def get_tags(request: TextTagRequest):
    """
    Synchronously run the full NLP tagging + summarization pipeline on text.
    Does NOT write to the database — useful for previewing tags before commit.

    Returns: zero-shot taxonomy tags, KeyBERT keyphrases, executive summary,
             and the merged ranked combined_tags list.
    """
    try:
        result = analyze_content(
            title=request.title or "",
            content=request.text,
            generate_summary=True,
        )
        return TagResponse(
            tags=list(result["zero_shot_scores"].keys()),
            confidence_scores=result["zero_shot_scores"],
            keybert_phrases=result["keybert_phrases"],
            combined_tags=result["combined_tags"],
            executive_summary=result["executive_summary"],
        )
    except Exception as e:
        logger.error(f"/get_tags error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Tagging failed: {str(e)}",
        )


# ─── POST /upload_content (ASYNC BACKGROUND) ──────────────────────────────────

@app.post(
    "/upload_content",
    response_model=Union[UploadAcceptedResponse, list[ArticleOut]],
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Ingestion"],
)
async def upload_content(
    request: ArticleCreateRequest,
    background_tasks: BackgroundTasks,
):
    """
    Ingest a single article. Behavior depends on `async_mode`:

    async_mode=True (default):
      - Registers the task, returns {task_id, status: "pending"} immediately.
      - FastAPI schedules NLP processing in a background thread.
      - Frontend polls GET /task_status/{task_id} until status == "done".
      - Response code: 202 Accepted

    async_mode=False:
      - Processes synchronously (blocks until NLP completes).
      - Returns ArticleOut list directly.
      - Useful for scripting or when the client cannot poll.
    """
    if request.async_mode:
        # Register task in store and return task_id immediately
        task_id = task_store.create(meta={"title": request.title[:60]})

        # Schedule background processing without blocking the response
        background_tasks.add_task(
            _process_article_background,
            task_id=task_id,
            title=request.title,
            content=request.content,
            tags=request.tags,
            tag_scores=request.tag_scores,
            source_file=request.source_file or "text_input",
        )

        logger.info(f"Task {task_id[:8]} queued for: {request.title!r}")
        return UploadAcceptedResponse(
            task_id=task_id,
            status="pending",
            title_preview=request.title[:60],
        )

    else:
        # Synchronous path — blocks until done (for scripting/testing)
        try:
            result = analyze_content(
                title=request.title,
                content=request.content,
                generate_summary=True,
            )
            with SessionLocal() as db:
                final_tags = request.tags if request.tags else result["combined_tags"]
                final_scores = request.tag_scores if request.tag_scores else result["tag_scores"]

                article = Article(
                    title=request.title,
                    content=request.content,
                    tags=final_tags,
                    tag_scores=final_scores,
                    executive_summary=result["executive_summary"],
                    source_file=request.source_file or "text_input",
                )
                article.set_embedding(result["embedding"])
                db.add(article)
                db.commit()
                db.refresh(article)
                add_to_index(result["embedding"], article.id)
                return [ArticleOut.model_validate(article)]
        except Exception as e:
            logger.error(f"/upload_content sync error: {e}", exc_info=True)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Upload failed: {str(e)}",
            )


# ─── GET /task_status/{task_id} ───────────────────────────────────────────────

@app.get("/task_status/{task_id}", response_model=TaskStatusResponse, tags=["Ingestion"])
async def get_task_status(task_id: str):
    """
    Poll the status of a background NLP processing task.

    Response `status` field progresses through:
        "pending" → "processing" → "done" | "failed"

    When `status == "done"`:
        `result` contains the saved ArticleOut objects.
    When `status == "failed"`:
        `error` contains the error message.

    The Streamlit frontend calls this on a 2-second polling interval
    until status is "done" or "failed", then stops polling.
    """
    entry = task_store.get(task_id)
    if entry is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task {task_id!r} not found. It may have expired.",
        )

    # Reconstruct ArticleOut objects from the stored dict if task is done
    result_articles = None
    if entry["status"] == TaskStatus.DONE and entry.get("result"):
        try:
            result_articles = [ArticleOut(**a) for a in entry["result"]]
        except Exception as e:
            logger.warning(f"Failed to deserialize task result: {e}")
            result_articles = None

    return TaskStatusResponse(
        task_id=entry["task_id"],
        status=entry["status"],
        created_at=entry["created_at"],
        completed_at=entry.get("completed_at"),
        result=result_articles,
        error=entry.get("error"),
        meta=entry.get("meta", {}),
    )


# ─── POST /upload_file ────────────────────────────────────────────────────────

@app.post(
    "/upload_file",
    response_model=UploadAcceptedResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Ingestion"],
)
async def upload_file(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None,
):
    """
    Upload a .txt or .csv file for batch background processing.
    Returns a task_id immediately; poll /task_status/{task_id} for results.

    CSV files: must have a 'content' or 'text' column; 'title' is optional.
    TXT files: treated as a single article using the filename as the title.
    """
    file_bytes = await file.read()
    filename = file.filename or "upload"

    # Parse file synchronously (fast — no NLP yet)
    try:
        if filename.endswith(".csv"):
            raw_articles = _parse_csv_to_articles(file_bytes)
        elif filename.endswith(".txt"):
            text = file_bytes.decode("utf-8", errors="replace")
            title = filename.replace(".txt", "").replace("_", " ").title()
            raw_articles = [{"title": title, "content": text}]
        else:
            raise HTTPException(
                status_code=400,
                detail="Unsupported file type. Please upload .txt or .csv files.",
            )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    if not raw_articles:
        raise HTTPException(status_code=400, detail="File contains no parseable articles.")

    # Register task and queue background processing
    task_id = task_store.create(meta={
        "filename": filename,
        "article_count": len(raw_articles),
    })

    background_tasks.add_task(
        _process_file_background,
        task_id=task_id,
        raw_articles=raw_articles,
        filename=filename,
    )

    logger.info(f"File task {task_id[:8]} queued: {len(raw_articles)} articles from {filename!r}")
    return UploadAcceptedResponse(
        task_id=task_id,
        status="pending",
        message=f"File received. Processing {len(raw_articles)} article(s) in background.",
        title_preview=filename,
    )


# ─── GET /get_recommendations/{article_id} ────────────────────────────────────

@app.get(
    "/get_recommendations/{article_id}",
    response_model=RecommendationResponse,
    tags=["Recommendations"],
)
async def get_recommendations(
    article_id: int,
    k: int = TOP_K_RECOMMENDATIONS,
    db: Session = Depends(get_db),
):
    """
    Return top-k semantically similar articles using FAISS cosine search.

    Math: After L2 normalization, inner_product(a, b) == cosine_similarity(a, b)
    FAISS IndexFlatIP returns scores in [-1, 1]; clamped to [0, 1] for display.
    """
    source = db.query(Article).filter(Article.id == article_id).first()
    if not source:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Article with id={article_id} not found.",
        )
    if source.embedding is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Source article has no embedding. Please re-process it.",
        )

    source_vec = source.get_embedding()
    similar_pairs = query_similar(source_vec, k=k, exclude_id=article_id)

    if not similar_pairs:
        return RecommendationResponse(source_article_id=article_id, recommendations=[])

    similar_ids = [aid for aid, _ in similar_pairs]
    articles = db.query(Article).filter(Article.id.in_(similar_ids)).all()
    articles_by_id = {a.id: a for a in articles}

    recommendations = []
    for aid, score in similar_pairs:
        if aid in articles_by_id:
            recommendations.append(
                RecommendationItem(
                    article=ArticleOut.model_validate(articles_by_id[aid]),
                    similarity_score=score,
                )
            )

    return RecommendationResponse(source_article_id=article_id, recommendations=recommendations)


# ─── GET /analytics ───────────────────────────────────────────────────────────

@app.get("/analytics", response_model=AnalyticsResponse, tags=["Analytics"])
async def get_analytics(db: Session = Depends(get_db)):
    """
    Return aggregate statistics about the article database and NLP pipeline.
    Includes tag frequency distribution, article counts, and model metadata.
    """
    from collections import Counter

    total_articles = db.query(Article).count()
    articles_with_embeddings = db.query(Article).filter(Article.embedding.isnot(None)).count()

    all_tags_flat: list = []
    for (tags,) in db.query(Article.tags).all():
        if tags:
            all_tags_flat.extend(tags)

    tag_counter = Counter(all_tags_flat)
    top_tags = [
        TagFrequency(tag=tag, count=count)
        for tag, count in tag_counter.most_common(20)
    ]

    return AnalyticsResponse(
        total_articles=total_articles,
        articles_with_embeddings=articles_with_embeddings,
        total_unique_tags=len(tag_counter),
        top_tags=top_tags,
        embedding_model=EMBEDDING_MODEL,
        zero_shot_model=ZERO_SHOT_MODEL,
        faiss_index_size=get_index_size(),
    )


# ─── GET /articles ─────────────────────────────────────────────────────────────

@app.get("/articles", response_model=PaginatedArticlesResponse, tags=["Articles"])
async def list_articles(
    page: int = 1,
    page_size: int = 20,
    search: Optional[str] = None,
    db: Session = Depends(get_db),
):
    """Paginated article list with optional title/content full-text search."""
    query = db.query(Article)
    if search:
        pattern = f"%{search}%"
        query = query.filter(
            (Article.title.ilike(pattern)) | (Article.content.ilike(pattern))
        )
    total = query.count()
    articles = (
        query.order_by(Article.created_at.desc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )
    return PaginatedArticlesResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[ArticleOut.model_validate(a) for a in articles],
    )


# ─── GET /articles/{id} ───────────────────────────────────────────────────────

@app.get("/articles/{article_id}", response_model=ArticleOut, tags=["Articles"])
async def get_article(article_id: int, db: Session = Depends(get_db)):
    """Return a single article by its database ID."""
    article = db.query(Article).filter(Article.id == article_id).first()
    if not article:
        raise HTTPException(status_code=404, detail=f"Article {article_id} not found.")
    return ArticleOut.model_validate(article)


# ─── DELETE /articles/{id} ────────────────────────────────────────────────────

@app.delete("/articles/{article_id}", response_model=DeleteResponse, tags=["Articles"])
async def delete_article(article_id: int, db: Session = Depends(get_db)):
    """
    Delete an article from SQLite and trigger a full FAISS index rebuild.
    FAISS IndexFlatIP does not support in-place deletion, so a full rebuild
    from the remaining DB records is required after every delete.
    """
    article = db.query(Article).filter(Article.id == article_id).first()
    if not article:
        raise HTTPException(status_code=404, detail=f"Article {article_id} not found.")

    db.delete(article)
    db.commit()
    rebuild_index_from_db(db)

    logger.info(f"Article {article_id} deleted. FAISS rebuilt with {get_index_size()} vectors.")
    return DeleteResponse(
        message=f"Article {article_id} deleted. FAISS index rebuilt.",
        deleted_id=article_id,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Entry Point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=BACKEND_HOST,
        port=BACKEND_PORT,
        reload=True,
        log_level="info",
    )
