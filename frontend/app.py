"""
app.py — Enterprise Educational Content Tagging & Recommendation Engine
        Streamlit Frontend v2.0

New features:
  - Background task polling: after submitting content, the UI displays a live
    status indicator and polls /task_status/{task_id} every 2 seconds until done.
  - Executive summary display: shows the AI-generated 2-sentence summary
    alongside tags in the article detail pane and cards.
"""

import os
import time
from typing import Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

# ─── Configuration ─────────────────────────────────────────────────────────────
API_BASE = "http://localhost:8000"
PAGE_UPLOAD = "upload"
PAGE_EXPLORE = "explore"
PAGE_ANALYTICS = "analytics"
POLL_INTERVAL_SECONDS = 2      # How often to poll /task_status
MAX_POLL_ATTEMPTS = 150        # 150 × 2s = 5 minutes max wait

# ─── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ContentIQ — AI Tagging Engine",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# Custom CSS — Premium Dark Glassmorphism Theme
# ═══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

/* ── Hide Streamlit Chrome ── */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── App Background ── */
.stApp {
    background: linear-gradient(135deg, #0a0e1a 0%, #0d1424 40%, #111827 100%);
    min-height: 100vh;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1424 0%, #111827 100%) !important;
    border-right: 1px solid rgba(99, 102, 241, 0.2);
}

/* ── Glassmorphism Card ── */
.glass-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(99, 102, 241, 0.2);
    border-radius: 16px;
    padding: 24px;
    backdrop-filter: blur(12px);
    margin-bottom: 20px;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
}
.glass-card:hover {
    border-color: rgba(99, 102, 241, 0.5);
    box-shadow: 0 12px 40px rgba(99, 102, 241, 0.15);
}

/* ── Tag Pills ── */
.tag-container { display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0; }
.tag-pill {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 5px 14px; border-radius: 999px;
    font-size: 12px; font-weight: 600; letter-spacing: 0.3px;
    border: 1px solid transparent;
    transition: transform 0.2s ease; cursor: default;
}
.tag-pill:hover { transform: translateY(-2px); }
.tag-zeroshot {
    background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(139,92,246,0.2));
    border-color: rgba(99,102,241,0.5); color: #a5b4fc;
}
.tag-keybert {
    background: linear-gradient(135deg, rgba(16,185,129,0.15), rgba(5,150,105,0.15));
    border-color: rgba(16,185,129,0.4); color: #6ee7b7;
}
.tag-combined {
    background: linear-gradient(135deg, rgba(245,158,11,0.15), rgba(217,119,6,0.15));
    border-color: rgba(245,158,11,0.4); color: #fcd34d;
}

/* ── Metric Cards ── */
.metric-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 12px; padding: 20px; text-align: center;
}
.metric-value {
    font-size: 36px; font-weight: 800;
    background: linear-gradient(135deg, #818cf8, #c084fc);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
}
.metric-label { font-size: 13px; color: #94a3b8; margin-top: 4px; font-weight: 500; }

/* ── Recommendation Card ── */
.rec-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(16,185,129,0.2);
    border-radius: 12px; padding: 16px; margin-bottom: 10px;
    transition: all 0.3s ease;
}
.rec-card:hover {
    border-color: rgba(16,185,129,0.5);
    background: rgba(16,185,129,0.05); transform: translateX(4px);
}
.rec-score {
    font-size: 11px; font-weight: 700; color: #34d399;
    background: rgba(16,185,129,0.15); padding: 2px 8px; border-radius: 999px;
}
.rec-title { font-size: 14px; font-weight: 600; color: #e2e8f0; margin: 6px 0 4px; }
.rec-snippet {
    font-size: 12px; color: #64748b; line-height: 1.5;
    display: -webkit-box; -webkit-line-clamp: 2;
    -webkit-box-orient: vertical; overflow: hidden;
}

/* ── Summary Box ── */
.summary-box {
    background: linear-gradient(135deg, rgba(99,102,241,0.08), rgba(139,92,246,0.08));
    border: 1px solid rgba(99,102,241,0.3);
    border-left: 3px solid #6366f1;
    border-radius: 10px; padding: 14px 16px; margin: 12px 0;
}
.summary-label {
    font-size: 10px; font-weight: 700; color: #818cf8;
    text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px;
}
.summary-text { font-size: 13px; color: #cbd5e1; line-height: 1.65; }

/* ── Task Status Badge ── */
.status-pending  { color: #fbbf24; background: rgba(251,191,36,0.1);  border-color: rgba(251,191,36,0.4); }
.status-processing { color: #60a5fa; background: rgba(96,165,250,0.1); border-color: rgba(96,165,250,0.4); }
.status-done     { color: #34d399; background: rgba(52,211,153,0.1);  border-color: rgba(52,211,153,0.4); }
.status-failed   { color: #f87171; background: rgba(248,113,113,0.1); border-color: rgba(248,113,113,0.4); }

/* ── Section Headers ── */
.section-header { font-size: 22px; font-weight: 700; color: #e2e8f0; margin-bottom: 4px; }
.section-sub { font-size: 13px; color: #64748b; margin-bottom: 20px; }

/* ── Buttons ── */
.stButton > button {
    width: 100%;
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    color: #94a3b8 !important; border-radius: 10px !important;
    padding: 10px 16px !important; font-weight: 500 !important;
    font-size: 14px !important; transition: all 0.2s ease !important;
    text-align: left !important; margin-bottom: 4px !important;
}
.stButton > button:hover {
    background: rgba(99,102,241,0.15) !important;
    border-color: rgba(99,102,241,0.6) !important;
    color: #818cf8 !important; transform: translateX(4px) !important;
}
.primary-btn > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important; color: white !important;
    font-weight: 600 !important; padding: 12px 24px !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.4) !important;
    transition: all 0.3s ease !important;
}
.primary-btn > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99,102,241,0.6) !important;
}

/* ── Text inputs ── */
.stTextArea textarea, .stTextInput input {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 10px !important; color: #e2e8f0 !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── File uploader ── */
[data-testid="stFileUploadDropzone"] {
    background: rgba(99,102,241,0.05) !important;
    border: 2px dashed rgba(99,102,241,0.4) !important;
    border-radius: 12px !important; transition: all 0.3s ease !important;
}
[data-testid="stFileUploadDropzone"]:hover {
    background: rgba(99,102,241,0.1) !important;
    border-color: rgba(99,102,241,0.7) !important;
}

/* ── Progress bar ── */
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, #6366f1, #8b5cf6, #c084fc) !important;
}

/* ── Sidebar logo ── */
.sidebar-logo {
    background: linear-gradient(135deg, #6366f1, #8b5cf6, #c084fc);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 28px; font-weight: 800; letter-spacing: -0.5px; margin-bottom: 4px;
}
.sidebar-tagline { font-size: 12px; color: #475569; margin-bottom: 24px; }
hr { border-color: rgba(99,102,241,0.2) !important; }
.stSpinner > div { border-top-color: #6366f1 !important; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Session State Initialization
# ═══════════════════════════════════════════════════════════════════════════════

def init_session_state():
    defaults = {
        "current_page": PAGE_UPLOAD,
        "generated_tags": None,
        "tag_selections": [],
        "last_uploaded_text": "",
        "last_uploaded_title": "",
        "articles_cache": None,
        "selected_article_id": None,
        "recommendations_cache": {},
        "analytics_cache": None,
        "pending_task_id": None,     # Task ID being polled
        "pending_task_type": None,   # "text" or "file"
        "last_committed_article": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()


# ═══════════════════════════════════════════════════════════════════════════════
# API Helper Functions
# ═══════════════════════════════════════════════════════════════════════════════

def api_get(path: str, params: dict = None) -> Optional[dict]:
    try:
        r = requests.get(f"{API_BASE}{path}", params=params, timeout=60)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        st.error("❌ Backend unreachable. Start the FastAPI server on port 8000.")
    except requests.Timeout:
        st.error("⏱️ Request timed out. Models may still be warming up.")
    except requests.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        st.error(f"❌ API {e.response.status_code}: {detail}")
    except Exception as e:
        st.error(f"❌ Error: {e}")
    return None


def api_post(path: str, json_data: dict = None, files=None, timeout: int = 120) -> Optional[dict]:
    try:
        if files:
            r = requests.post(f"{API_BASE}{path}", files=files, timeout=timeout)
        else:
            r = requests.post(f"{API_BASE}{path}", json=json_data, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        st.error("❌ Backend unreachable. Start the FastAPI server on port 8000.")
    except requests.Timeout:
        st.error("⏱️ Request timed out.")
    except requests.HTTPError as e:
        try:
            detail = e.response.json().get("detail", str(e))
        except Exception:
            detail = str(e)
        st.error(f"❌ API {e.response.status_code}: {detail}")
    except Exception as e:
        st.error(f"❌ Error: {e}")
    return None


def api_delete(path: str) -> Optional[dict]:
    try:
        r = requests.delete(f"{API_BASE}{path}", timeout=60)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"❌ Delete failed: {e}")
    return None


def check_backend_health() -> bool:
    try:
        return requests.get(f"{API_BASE}/health", timeout=4).status_code == 200
    except Exception:
        return False


def poll_task_until_done(task_id: str, status_container) -> Optional[dict]:
    """
    Poll /task_status/{task_id} every POLL_INTERVAL_SECONDS until the task
    reaches 'done' or 'failed' status. Updates the provided Streamlit container
    with live status messages.

    Returns the final task entry dict, or None on timeout/error.
    """
    for attempt in range(MAX_POLL_ATTEMPTS):
        time.sleep(POLL_INTERVAL_SECONDS)
        task = api_get(f"/task_status/{task_id}")
        if not task:
            return None

        task_status = task.get("status", "unknown")

        if task_status == "processing":
            status_container.markdown(
                f'<div style="color:#60a5fa;font-size:13px;">⚙️ NLP processing... (attempt {attempt + 1})</div>',
                unsafe_allow_html=True,
            )
        elif task_status == "done":
            return task
        elif task_status == "failed":
            return task
        # else: still pending, keep polling

    return None  # Timed out


# ═══════════════════════════════════════════════════════════════════════════════
# UI Component Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def render_tag_pills(tags: List[str], pill_class: str = "tag-combined") -> str:
    if not tags:
        return "<span style='color:#475569;font-size:13px;'>No tags.</span>"
    pills = "".join(
        f'<span class="tag-pill {pill_class}">🏷️ {tag}</span>' for tag in tags
    )
    return f'<div class="tag-container">{pills}</div>'


def render_summary_box(summary: str) -> str:
    if not summary:
        return ""
    return f"""
    <div class="summary-box">
        <div class="summary-label">🤖 AI Executive Summary</div>
        <div class="summary-text">{summary}</div>
    </div>
    """


def render_confidence_pills(scores: Dict[str, float]) -> str:
    if not scores:
        return "<span style='color:#475569;font-size:13px;'>No taxonomy tags.</span>"
    pills = ""
    for tag, score in sorted(scores.items(), key=lambda x: -x[1]):
        bar_width = int(score * 100)
        pills += f"""
        <div style="display:flex;align-items:center;gap:10px;margin:6px 0;">
            <span class="tag-pill tag-zeroshot">🎓 {tag}</span>
            <div style="flex:1;background:rgba(99,102,241,0.1);border-radius:999px;height:6px;overflow:hidden;">
                <div style="width:{bar_width}%;height:100%;background:linear-gradient(90deg,#6366f1,#8b5cf6);border-radius:999px;"></div>
            </div>
            <span style="font-size:12px;color:#818cf8;font-weight:600;min-width:40px;">{score:.0%}</span>
        </div>
        """
    return f'<div style="padding:8px 0;">{pills}</div>'


def render_recommendation_card(rec: dict) -> str:
    article = rec["article"]
    score = rec["similarity_score"]
    title = article.get("title", "Untitled")
    snippet = article.get("content", "")[:120] + "..."
    summary = article.get("executive_summary", "")
    tags = article.get("tags", [])[:3]
    tag_html = " ".join(
        f'<span style="font-size:10px;background:rgba(16,185,129,0.15);color:#6ee7b7;padding:2px 8px;border-radius:999px;">{t}</span>'
        for t in tags
    )
    summary_html = (
        f'<div style="font-size:11px;color:#818cf8;font-style:italic;margin-top:6px;line-height:1.5;">'
        f'💡 {summary[:100]}...</div>' if summary else ""
    )
    return f"""
    <div class="rec-card">
        <div style="display:flex;align-items:center;justify-content:space-between;">
            <span class="rec-score">⚡ {score:.0%} match</span>
            <div>{tag_html}</div>
        </div>
        <div class="rec-title">{title}</div>
        <div class="rec-snippet">{snippet}</div>
        {summary_html}
    </div>
    """


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar Navigation
# ═══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown('<div class="sidebar-logo">🧠 ContentIQ</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-tagline">Enterprise AI Tagging & Recommendation Engine v2</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("**Navigation**")

    for page_key, label in [
        (PAGE_UPLOAD,    "📤  Upload & Tag"),
        (PAGE_EXPLORE,   "🔍  Explore & Recommend"),
        (PAGE_ANALYTICS, "📊  Analytics Dashboard"),
    ]:
        if st.button(label, key=f"nav_{page_key}"):
            st.session_state.current_page = page_key
            st.rerun()

    # Pending task indicator in sidebar
    if st.session_state.pending_task_id:
        st.markdown("---")
        st.markdown(
            f'<div style="font-size:12px;color:#60a5fa;padding:8px;background:rgba(96,165,250,0.1);border-radius:8px;border:1px solid rgba(96,165,250,0.3);">'
            f'⏳ Task processing...<br><span style="font-size:10px;color:#475569;">{st.session_state.pending_task_id[:16]}...</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    is_healthy = check_backend_health()
    status_color = "#22c55e" if is_healthy else "#ef4444"
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;font-size:12px;">'
        f'<span style="color:{status_color};">{"🟢" if is_healthy else "🔴"}</span>'
        f'<span style="color:#94a3b8;">{"Backend Online" if is_healthy else "Backend Offline"}</span></div>',
        unsafe_allow_html=True,
    )
    if is_healthy:
        health = api_get("/health")
        if health:
            st.markdown(
                f'<div style="font-size:11px;color:#475569;margin-top:6px;">'
                f'FAISS: {health.get("faiss_index_size", 0)} vectors</div>',
                unsafe_allow_html=True,
            )
    st.markdown("---")
    st.markdown(
        '<div style="font-size:11px;color:#334155;">Embeddings: all-MiniLM-L6-v2<br>'
        'Tagger: Zero-Shot + KeyBERT<br>Summary: DistilBART CNN<br>Index: FAISS IndexFlatIP</div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1: Upload & Tag
# ═══════════════════════════════════════════════════════════════════════════════

def page_upload():
    st.markdown('<div class="section-header">📤 Upload & Tag Content</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Ingest educational content · AI generates taxonomy tags + keyphrases + executive summary · Async background processing.</div>', unsafe_allow_html=True)

    tab_text, tab_file = st.tabs(["✍️  Direct Text Input", "📁  File Upload (.txt / .csv)"])

    # ────────────────────────────────────────────────────────────────────────────
    # TAB 1: Text Input
    # ────────────────────────────────────────────────────────────────────────────
    with tab_text:
        col_input, col_preview = st.columns([3, 2], gap="large")

        with col_input:
            st.markdown('<div class="glass-card">', unsafe_allow_html=True)
            title_input = st.text_input(
                "📌 Article Title",
                value=st.session_state.last_uploaded_title,
                placeholder="e.g., Introduction to Neural Networks",
            )
            content_input = st.text_area(
                "📝 Article Content",
                value=st.session_state.last_uploaded_text,
                placeholder="Paste your educational content here (minimum 20 chars)...",
                height=240,
            )
            word_count = len(content_input.split()) if content_input else 0
            st.markdown(
                f'<div style="font-size:11px;color:#475569;text-align:right;">{word_count} words</div>',
                unsafe_allow_html=True,
            )
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="primary-btn">', unsafe_allow_html=True)
            analyze_clicked = st.button(
                "🧠  Analyze & Generate Tags",
                key="btn_analyze",
                disabled=len(content_input.strip()) < 20,
            )
            st.markdown('</div>', unsafe_allow_html=True)

            if analyze_clicked:
                st.session_state.last_uploaded_text = content_input
                st.session_state.last_uploaded_title = title_input
                st.session_state.generated_tags = None
                st.session_state.tag_selections = []

                prog = st.progress(0, text="🔍 Tokenizing...")
                with st.spinner("Running NLP pipeline: zero-shot + KeyBERT + DistilBART summarization..."):
                    prog.progress(20, text="🎓 Zero-shot classification...")
                    result = api_post("/get_tags", json_data={
                        "text": content_input,
                        "title": title_input,
                    })
                    prog.progress(70, text="📊 Extracting keyphrases...")
                    time.sleep(0.3)
                    prog.progress(90, text="✍️ Generating executive summary...")
                    time.sleep(0.2)
                    prog.progress(100, text="✅ Done!")

                if result:
                    st.session_state.generated_tags = result
                    st.session_state.tag_selections = result.get("combined_tags", [])
                    st.toast("✅ Analysis complete!", icon="🏷️")
                    time.sleep(0.2)
                    prog.empty()
                    st.rerun()

        with col_preview:
            if st.session_state.generated_tags:
                tags_data = st.session_state.generated_tags

                # ── Executive Summary ──────────────────────────────────────────
                summary = tags_data.get("executive_summary", "")
                if summary:
                    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                    st.markdown(render_summary_box(summary), unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                # ── Zero-shot Taxonomy Tags ────────────────────────────────────
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown("**🎓 Taxonomy Tags** *(Zero-Shot Classification)*")
                st.markdown(
                    render_confidence_pills(tags_data.get("confidence_scores", {})),
                    unsafe_allow_html=True,
                )
                st.markdown('</div>', unsafe_allow_html=True)

                # ── KeyBERT Keyphrases ─────────────────────────────────────────
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown("**🔑 Extracted Keyphrases** *(KeyBERT)*")
                st.markdown(
                    render_tag_pills(tags_data.get("keybert_phrases", []), "tag-keybert"),
                    unsafe_allow_html=True,
                )
                st.markdown('</div>', unsafe_allow_html=True)

                # ── Editable Final Tags ────────────────────────────────────────
                st.markdown('<div class="glass-card">', unsafe_allow_html=True)
                st.markdown("**✏️ Final Tags** *(Edit before committing)*")
                all_options = list(dict.fromkeys(
                    tags_data.get("combined_tags", []) + tags_data.get("keybert_phrases", [])
                ))
                selected_tags = st.multiselect(
                    "Modify tags:",
                    options=all_options,
                    default=st.session_state.tag_selections,
                    key="final_tags_select",
                    label_visibility="collapsed",
                )
                st.session_state.tag_selections = selected_tags
                st.markdown(
                    render_tag_pills(selected_tags, "tag-combined"),
                    unsafe_allow_html=True,
                )
                st.markdown('</div>', unsafe_allow_html=True)

                # ── Commit Button → Background Task ───────────────────────────
                st.markdown('<div class="primary-btn">', unsafe_allow_html=True)
                commit_clicked = st.button("💾  Commit to Database (Background)", key="btn_commit")
                st.markdown('</div>', unsafe_allow_html=True)

                if commit_clicked:
                    if not st.session_state.last_uploaded_title.strip():
                        st.warning("⚠️ Please provide a title first.")
                    else:
                        with st.spinner("Submitting to background worker..."):
                            commit_result = api_post("/upload_content", json_data={
                                "title": st.session_state.last_uploaded_title,
                                "content": st.session_state.last_uploaded_text,
                                "tags": st.session_state.tag_selections,
                                "tag_scores": tags_data.get("confidence_scores", {}),
                                "source_file": "text_input",
                                "async_mode": True,
                            })

                        if commit_result and commit_result.get("task_id"):
                            st.session_state.pending_task_id = commit_result["task_id"]
                            st.session_state.pending_task_type = "text"
                            st.session_state.generated_tags = None
                            st.session_state.tag_selections = []
                            st.session_state.last_uploaded_text = ""
                            st.session_state.last_uploaded_title = ""
                            st.toast("⏳ Sent to background! Tracking progress...", icon="🚀")
                            st.rerun()
            else:
                st.markdown(
                    """<div class="glass-card" style="text-align:center;padding:40px 20px;">
                        <div style="font-size:48px;margin-bottom:16px;">🧠</div>
                        <div style="font-size:16px;font-weight:600;color:#e2e8f0;margin-bottom:8px;">AI Analysis Preview</div>
                        <div style="font-size:13px;color:#475569;">
                            Enter content → click <strong style="color:#818cf8;">Analyze</strong><br>
                            to see tags + AI executive summary here.
                        </div>
                    </div>""",
                    unsafe_allow_html=True,
                )

    # ────────────────────────────────────────────────────────────────────────────
    # TAB 2: File Upload
    # ────────────────────────────────────────────────────────────────────────────
    with tab_file:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("**Supported:** `.txt` (single article) · `.csv` (batch: `title` + `content` columns)")
        uploaded_file = st.file_uploader(
            "Drop your file here", type=["txt", "csv"],
            key="file_uploader", label_visibility="collapsed",
        )
        st.markdown('</div>', unsafe_allow_html=True)

        if uploaded_file:
            st.markdown(
                f'<div style="font-size:13px;color:#94a3b8;margin-bottom:12px;">'
                f'📄 <strong style="color:#818cf8;">{uploaded_file.name}</strong> ({uploaded_file.size:,} bytes)</div>',
                unsafe_allow_html=True,
            )
            st.markdown('<div class="primary-btn">', unsafe_allow_html=True)
            process_file = st.button("🚀  Process File in Background", key="btn_process_file")
            st.markdown('</div>', unsafe_allow_html=True)

            if process_file:
                with st.spinner("Uploading file and queuing background processing..."):
                    file_bytes = uploaded_file.read()
                    files = {"file": (uploaded_file.name, file_bytes, uploaded_file.type)}
                    result = api_post("/upload_file", files=files, timeout=60)

                if result and result.get("task_id"):
                    st.session_state.pending_task_id = result["task_id"]
                    st.session_state.pending_task_type = "file"
                    st.toast(f"⏳ File queued: {result.get('message', '')}", icon="🚀")
                    st.rerun()

    # ────────────────────────────────────────────────────────────────────────────
    # Background Task Progress Tracker
    # ────────────────────────────────────────────────────────────────────────────
    if st.session_state.pending_task_id:
        task_id = st.session_state.pending_task_id
        st.markdown("---")
        st.markdown("### ⚙️ Background Task Progress")

        st.markdown(
            f'<div style="font-size:12px;color:#64748b;margin-bottom:8px;">'
            f'Task ID: <code style="color:#818cf8;">{task_id}</code></div>',
            unsafe_allow_html=True,
        )

        # Single poll on each Streamlit rerun
        task_data = api_get(f"/task_status/{task_id}")

        if task_data:
            current_status = task_data.get("status", "unknown")

            status_configs = {
                "pending":    ("🟡", "#fbbf24", "Queued — waiting for NLP worker"),
                "processing": ("🔵", "#60a5fa", "NLP processing in background..."),
                "done":       ("🟢", "#34d399", "Processing complete!"),
                "failed":     ("🔴", "#f87171", "Processing failed"),
            }
            icon, color, label = status_configs.get(
                current_status, ("⚪", "#94a3b8", current_status)
            )

            st.markdown(
                f'<div style="display:flex;align-items:center;gap:12px;padding:16px;'
                f'background:rgba(255,255,255,0.03);border-radius:12px;border:1px solid {color}33;">'
                f'<span style="font-size:20px;">{icon}</span>'
                f'<div><div style="font-size:14px;font-weight:600;color:{color};">{label}</div>'
                f'<div style="font-size:11px;color:#475569;margin-top:2px;">Status: {current_status}</div></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if current_status in ("pending", "processing"):
                # Auto-refresh every 2 seconds while task is running
                time.sleep(POLL_INTERVAL_SECONDS)
                st.rerun()

            elif current_status == "done":
                results = task_data.get("result", [])
                st.session_state.pending_task_id = None
                st.session_state.articles_cache = None
                st.session_state.analytics_cache = None
                st.balloons()
                st.toast(f"🎉 {len(results)} article(s) indexed!", icon="✅")

                # Show saved article cards
                if results:
                    st.markdown(f"#### ✅ Saved {len(results)} Article(s)")
                    for art in results[:3]:
                        tags = art.get("tags", [])
                        summary = art.get("executive_summary", "")
                        st.markdown(
                            f'<div class="glass-card">'
                            f'<div style="font-size:15px;font-weight:700;color:#e2e8f0;margin-bottom:8px;">{art.get("title", "Untitled")}</div>'
                            f'{render_summary_box(summary) if summary else ""}'
                            f'{render_tag_pills(tags, "tag-combined")}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                st.rerun()

            elif current_status == "failed":
                st.session_state.pending_task_id = None
                error = task_data.get("error", "Unknown error")
                st.error(f"❌ Processing failed: {error}")

        col_cancel, _ = st.columns([1, 3])
        with col_cancel:
            if st.button("✖ Cancel Tracking", key="btn_cancel_task"):
                st.session_state.pending_task_id = None
                st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2: Explore & Recommend
# ═══════════════════════════════════════════════════════════════════════════════

def page_explore():
    st.markdown('<div class="section-header">🔍 Explore & Discover</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Browse your content library and get FAISS-powered semantic recommendations.</div>', unsafe_allow_html=True)

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([3, 1, 1])
    with ctrl_col1:
        search_query = st.text_input("🔎", placeholder="Search by title or content...", label_visibility="collapsed", key="explore_search")
    with ctrl_col2:
        page_size = st.selectbox("Per page", [10, 20, 50], index=1, label_visibility="collapsed")
    with ctrl_col3:
        if st.button("🔄  Refresh", key="btn_refresh"):
            st.session_state.articles_cache = None
            st.rerun()

    params = {"page_size": page_size}
    if search_query:
        params["search"] = search_query

    cache_key = f"{search_query}_{page_size}"
    if st.session_state.articles_cache is None or st.session_state.get("_cache_key") != cache_key:
        with st.spinner("Fetching articles..."):
            data = api_get("/articles", params=params)
        if data:
            st.session_state.articles_cache = data
            st.session_state._cache_key = cache_key

    if not st.session_state.articles_cache:
        st.markdown(
            '<div class="glass-card" style="text-align:center;padding:48px;">'
            '<div style="font-size:48px;">📚</div>'
            '<div style="font-size:16px;font-weight:600;color:#e2e8f0;margin:12px 0;">No articles yet</div>'
            '<div style="font-size:13px;color:#475569;">Upload content via the Upload & Tag page.</div>'
            '</div>',
            unsafe_allow_html=True,
        )
        return

    articles = st.session_state.articles_cache.get("items", [])
    total = st.session_state.articles_cache.get("total", 0)
    st.markdown(f'<div style="font-size:12px;color:#475569;margin-bottom:12px;">Showing {len(articles)} of {total} articles</div>', unsafe_allow_html=True)

    list_col, rec_col = st.columns([3, 2], gap="large")

    with list_col:
        if not articles:
            st.info("No articles match your search.")
            return

        df = pd.DataFrame([{
            "ID": a["id"],
            "Title": a["title"],
            "Tags": ", ".join(a.get("tags", [])[:3]),
            "Date": a.get("created_at", "")[:10],
            "Source": a.get("source_file", "—"),
        } for a in articles])

        st.dataframe(
            df, use_container_width=True, hide_index=True,
            column_config={
                "ID": st.column_config.NumberColumn("ID", width="small"),
                "Title": st.column_config.TextColumn("Title", width="large"),
                "Tags": st.column_config.TextColumn("Top Tags"),
                "Date": st.column_config.TextColumn("Date", width="small"),
                "Source": st.column_config.TextColumn("Source", width="medium"),
            },
        )

        st.markdown("#### 📖 View Article Details")
        article_options = {f"[{a['id']}] {a['title'][:60]}": a["id"] for a in articles}
        selected_label = st.selectbox("Select an article:", options=list(article_options.keys()), label_visibility="collapsed", key="article_selector")
        selected_id = article_options.get(selected_label)

        if selected_id != st.session_state.selected_article_id:
            st.session_state.selected_article_id = selected_id

        if st.session_state.selected_article_id:
            selected_article = next((a for a in articles if a["id"] == st.session_state.selected_article_id), None)
            if selected_article:
                with st.expander(f"📄 {selected_article['title']}", expanded=True):
                    # Executive summary in the detail pane
                    summary = selected_article.get("executive_summary", "")
                    if summary:
                        st.markdown(render_summary_box(summary), unsafe_allow_html=True)
                    st.markdown(render_tag_pills(selected_article.get("tags", []), "tag-combined"), unsafe_allow_html=True)
                    st.markdown(
                        f'<div style="color:#94a3b8;font-size:13px;line-height:1.7;max-height:200px;overflow-y:auto;">'
                        f'{selected_article.get("content", "")[:800]}...</div>',
                        unsafe_allow_html=True,
                    )
                    if st.button(f"🗑️ Delete Article #{selected_article['id']}", key=f"del_{selected_article['id']}"):
                        with st.spinner("Deleting and rebuilding FAISS index..."):
                            del_result = api_delete(f"/articles/{selected_article['id']}")
                        if del_result:
                            st.toast("🗑️ Article deleted.", icon="✅")
                            st.session_state.articles_cache = None
                            st.session_state.selected_article_id = None
                            st.rerun()

    with rec_col:
        st.markdown('<div style="font-size:14px;font-weight:700;color:#e2e8f0;margin-bottom:12px;">⚡ Semantic Recommendations</div>', unsafe_allow_html=True)
        if st.session_state.selected_article_id:
            aid = st.session_state.selected_article_id
            rec_cache_key = f"rec_{aid}"
            if rec_cache_key not in st.session_state.recommendations_cache:
                with st.spinner("🔍 FAISS searching..."):
                    rec_data = api_get(f"/get_recommendations/{aid}", params={"k": 5})
                if rec_data:
                    st.session_state.recommendations_cache[rec_cache_key] = rec_data

            rec_data = st.session_state.recommendations_cache.get(rec_cache_key)
            if rec_data:
                recs = rec_data.get("recommendations", [])
                if recs:
                    for rec in recs:
                        st.markdown(render_recommendation_card(rec), unsafe_allow_html=True)
                else:
                    st.markdown(
                        '<div class="glass-card" style="text-align:center;padding:24px;">'
                        '<div style="font-size:32px;">🔍</div>'
                        '<div style="font-size:13px;color:#475569;margin-top:8px;">No similar articles found.<br>Add more content to enable recommendations.</div>'
                        '</div>',
                        unsafe_allow_html=True,
                    )
        else:
            st.markdown(
                '<div class="glass-card" style="text-align:center;padding:32px;">'
                '<div style="font-size:40px;margin-bottom:12px;">🎯</div>'
                '<div style="font-size:14px;font-weight:600;color:#e2e8f0;margin-bottom:6px;">Select an article</div>'
                '<div style="font-size:12px;color:#475569;">Choose an article to see FAISS-powered semantic recommendations.</div>'
                '</div>',
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3: Analytics Dashboard
# ═══════════════════════════════════════════════════════════════════════════════

def page_analytics():
    st.markdown('<div class="section-header">📊 Analytics Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-sub">Real-time insights into your content library and NLP pipeline performance.</div>', unsafe_allow_html=True)

    _, col_btn = st.columns([5, 1])
    with col_btn:
        if st.button("🔄 Refresh", key="analytics_refresh"):
            st.session_state.analytics_cache = None

    if st.session_state.analytics_cache is None:
        with st.spinner("Fetching analytics..."):
            data = api_get("/analytics")
        if data:
            st.session_state.analytics_cache = data

    if not st.session_state.analytics_cache:
        st.error("Could not load analytics. Ensure the backend is running.")
        return

    analytics = st.session_state.analytics_cache

    # ── KPI Row ───────────────────────────────────────────────────────────────
    m1, m2, m3, m4 = st.columns(4)
    for col, value, label, icon in [
        (m1, analytics.get("total_articles", 0),   "Total Articles",   "📚"),
        (m2, analytics.get("articles_with_embeddings", 0), "FAISS Indexed", "🧮"),
        (m3, analytics.get("total_unique_tags", 0), "Unique Tags",      "🏷️"),
        (m4, analytics.get("faiss_index_size", 0),  "FAISS Vectors",    "⚡"),
    ]:
        with col:
            st.markdown(
                f'<div class="metric-card"><div style="font-size:24px;">{icon}</div>'
                f'<div class="metric-value">{value:,}</div>'
                f'<div class="metric-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    chart_col, model_col = st.columns([3, 2], gap="large")

    with chart_col:
        top_tags = analytics.get("top_tags", [])
        if top_tags:
            df_tags = pd.DataFrame(top_tags).head(15)
            fig = px.bar(
                df_tags, x="count", y="tag", orientation="h",
                title="Top 15 Most Used Tags",
                color="count", color_continuous_scale=["#312e81", "#6366f1", "#a5b4fc"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family="Inter", color="#94a3b8", size=12),
                title=dict(font=dict(color="#e2e8f0", size=16)),
                coloraxis_showscale=False, margin=dict(l=0, r=0, t=40, b=0),
                xaxis=dict(gridcolor="rgba(99,102,241,0.1)"),
                yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No tag data yet. Upload some articles first.")

    with model_col:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("**🤖 NLP Pipeline Config**")
        st.markdown("---")
        for k, v in {
            "Embedding Model": analytics.get("embedding_model", "—"),
            "Zero-Shot Model": analytics.get("zero_shot_model", "—"),
            "Summarizer": "DistilBART CNN 12-6",
            "Vector Dimensions": "384",
            "Index Type": "FAISS IndexFlatIP",
            "Similarity Metric": "Cosine (L2 Norm)",
        }.items():
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;padding:8px 0;border-bottom:1px solid rgba(99,102,241,0.1);">'
                f'<span style="font-size:12px;color:#64748b;">{k}</span>'
                f'<span style="font-size:12px;color:#a5b4fc;font-weight:600;">{v}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
        st.markdown('</div>', unsafe_allow_html=True)

        total = max(analytics.get("total_articles", 1), 1)
        indexed = analytics.get("articles_with_embeddings", 0)
        fig_donut = go.Figure(data=[go.Pie(
            labels=["Indexed", "Pending"], values=[indexed, max(total - indexed, 0)],
            hole=0.7, marker_colors=["#6366f1", "#1e1b4b"], textinfo="none",
        )])
        fig_donut.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", showlegend=False,
            margin=dict(l=0, r=0, t=0, b=0), height=160,
            annotations=[dict(
                text=f"<b>{indexed/total:.0%}</b><br>indexed",
                x=0.5, y=0.5, font_size=16, showarrow=False,
                font=dict(color="#818cf8"),
            )],
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    if top_tags:
        st.markdown("### 🏷️ Full Tag Frequency Table")
        df_full = pd.DataFrame(top_tags)
        st.dataframe(
            df_full, use_container_width=True,
            column_config={
                "tag": st.column_config.TextColumn("Tag", width="large"),
                "count": st.column_config.NumberColumn("Count", width="small"),
            },
        )
        st.download_button(
            "⬇️  Export Tag Report (CSV)",
            data=df_full.to_csv(index=False).encode(),
            file_name="tag_analytics.csv",
            mime="text/csv",
            key="download_csv",
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Router
# ═══════════════════════════════════════════════════════════════════════════════

page = st.session_state.current_page
if page == PAGE_UPLOAD:
    page_upload()
elif page == PAGE_EXPLORE:
    page_explore()
elif page == PAGE_ANALYTICS:
    page_analytics()
else:
    page_upload()
