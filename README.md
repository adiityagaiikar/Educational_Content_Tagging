# Enterprise Educational Content Tagging & Recommendation Engine

This repository contains the source code for a production-grade, locally deployable Educational Content Tagging and Recommendation Engine built using FastAPI, Streamlit, SentenceTransformers, and FAISS.

## Architecture Pivot: Native Local Execution

This project has been updated to run natively on your machine, completely bypassing Docker. The API routing has been updated to ensure the frontend communicates seamlessly with `http://localhost:8000`.

### Prerequisites

Ensure you have Python installed on your system.
(Recommended version: Python 3.10+)

### Setup Instructions

Follow these exact terminal commands to set up the environment and launch both the backend and frontend.

#### 1. Setup Virtual Environment and Install Dependencies

Open a terminal in the project directory and run:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
# source venv/bin/activate

# Install all required dependencies
pip install -r requirements.txt
```

#### 2. Start the Backend Server (FastAPI)

While your virtual environment is active, start the FastAPI backend:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

*The backend API documentation will be available at: http://127.0.0.1:8000/docs*

#### 3. Start the Frontend Application (Streamlit)

Open a **second terminal** in the project directory, activate the same virtual environment, and start the frontend:

```bash
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
# source venv/bin/activate

streamlit run frontend/app.py
```

*The Streamlit App will automatically open in your browser, or you can access it at: http://localhost:8501*

## Stack Details

- **Backend**: FastAPI
- **Frontend**: Streamlit
- **Database**: SQLite with SQLAlchemy ORM
- **NLP Models**: 
    - `sentence-transformers/all-MiniLM-L6-v2` (Embeddings)
    - `facebook/bart-large-cnn` or `sshleifer/distilbart-cnn-12-6` (Summarization)
- **Search**: FAISS (Facebook AI Similarity Search)
- **Keyphrase Extraction**: KeyBERT
