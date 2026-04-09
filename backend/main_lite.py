import logging
import time
from fastapi import FastAPI, BackgroundTasks, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from backend.database import SessionLocal, init_db
from backend.models import Article, TaskStatus
from backend.task_store import task_store
from backend.nlp_lite import analyze_content, preload_all_models
from backend.config import SQLITE_URL, FAISS_INDEX_PATH

# Logging Configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Enterprise AI Content Engine (LITE)")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Dependency to get DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.on_event("startup")
def startup_event():
    logger.info("Starting up LITE Backend...")
    init_db()
    preload_all_models()

@app.get("/health")
def health_check():
    return {"status": "healthy", "mode": "LITE"}

@app.post("/upload_content")
async def upload_content(background_tasks: BackgroundTasks, file: UploadFile = File(...), db: Session = Depends(get_db)):
    task_id = f"task_{int(time.time())}"
    task_store.update(task_id, "PENDING")
    
    # In Lite mode, we just return dummy data directly or simulate a short delay
    background_tasks.add_task(_process_lite, task_id, file.filename, db)
    return {"task_id": task_id, "message": "Content received (LITE MODE)"}

def _process_lite(task_id: str, filename: str, db: Session):
    task_store.update(task_id, "PROCESSING")
    time.sleep(2) # Simulate work
    result = analyze_content("Mock text from filename: " + filename)
    
    # Save to DB
    new_article = Article(
        title=filename,
        content="LITE MODE: Full text extraction skipped.",
        summary=result["summary"],
        tags=",".join(result["tags"])
    )
    db.add(new_article)
    db.commit()
    
    task_store.update(task_id, "COMPLETED", {"article_id": new_article.id})

@app.get("/task_status/{task_id}")
async def get_task_status(task_id: str):
    status = task_store.get(task_id)
    if not status:
        raise HTTPException(status_code=404, detail="Task not found")
    return status

@app.get("/get_articles")
async def get_articles(db: Session = Depends(get_db)):
    return db.query(Article).all()
