"""
config.py — Central configuration for the Enterprise Content Tagging Engine.
All magic strings and tunable constants live here so nothing is hardcoded
across the rest of the codebase.
"""

from pathlib import Path

# ─── Project Root ────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent

# ─── Persistence ─────────────────────────────────────────────────────────────
# In Docker, this is mounted to a persistent volume at /app/data
# Locally, it creates a data/ directory in the project root.
DATA_DIR = BASE_DIR.parent / "data"
DATA_DIR.mkdir(exist_ok=True)

SQLITE_URL: str = f"sqlite:///{DATA_DIR / 'content.db'}"

# ─── NLP Models ──────────────────────────────────────────────────────────────
# Sentence embedding model — 384-dimensional vectors, fast & accurate
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

# Zero-shot NLI model for taxonomy classification.
# Lighter alternative: "cross-encoder/nli-MiniLM2-L6-H768" (~90 MB)
ZERO_SHOT_MODEL: str = "cross-encoder/nli-MiniLM2-L6-H768"

# Summarization model for generative executive summary generation.
# sshleifer/distilbart-cnn-12-6 is a distilled BART fine-tuned on CNN/DailyMail.
# ~306MB — produces clean 2-sentence abstractive summaries.
SUMMARIZATION_MODEL: str = "sshleifer/distilbart-cnn-12-6"

# KeyBERT settings
KEYBERT_TOP_N: int = 8          # Max keyphrases to extract
KEYBERT_NGRAM_RANGE: tuple = (1, 2)  # Unigrams + bigrams

# Confidence threshold — tags below this from zero-shot are dropped
TAG_CONFIDENCE_THRESHOLD: float = 0.25

# Maximum tags to return per article (combined zero-shot + keybert)
MAX_TAGS: int = 10

# ─── FAISS ───────────────────────────────────────────────────────────────────
FAISS_INDEX_PATH: str = str(DATA_DIR / "faiss.index")
FAISS_ID_MAP_PATH: str = str(DATA_DIR / "faiss_id_map.json")
EMBEDDING_DIM: int = 384          # Must match all-MiniLM-L6-v2 output dim
TOP_K_RECOMMENDATIONS: int = 5   # Default number of similar articles to return

# ─── Educational Topic Taxonomy ──────────────────────────────────────────────
# These labels are used by the zero-shot classifier to align content with
# standard educational subject areas.
CANDIDATE_LABELS: list[str] = [
    "Mathematics",
    "Statistics and Probability",
    "Physics",
    "Chemistry",
    "Biology",
    "Computer Science",
    "Artificial Intelligence and Machine Learning",
    "Data Science",
    "Programming and Software Development",
    "Algorithms and Data Structures",
    "Databases",
    "Networking and Cybersecurity",
    "History",
    "Geography",
    "Political Science",
    "Economics and Finance",
    "Psychology",
    "Philosophy",
    "Literature and Writing",
    "Linguistics",
    "Environmental Science",
    "Astronomy",
    "Engineering",
    "Medicine and Healthcare",
    "Education and Pedagogy",
]

# ─── API ─────────────────────────────────────────────────────────────────────
BACKEND_HOST: str = "0.0.0.0"
BACKEND_PORT: int = 8000
FRONTEND_URL: str = "http://localhost:8501"
API_BASE_URL: str = "http://localhost:8000"

# ─── CSV Upload ───────────────────────────────────────────────────────────────
# Accepted column names for title and content (case-insensitive matching applied)
CSV_TITLE_COLS: list[str] = ["title", "heading", "name"]
CSV_CONTENT_COLS: list[str] = ["content", "text", "body", "article", "description"]
