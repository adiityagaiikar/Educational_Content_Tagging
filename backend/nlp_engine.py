"""
nlp_engine.py — Core NLP pipeline: sentence embeddings, zero-shot tagging,
                KeyBERT, and generative AI summarization.

Architecture:
  1. SentenceTransformer generates dense 384-dim embeddings for semantic search.
  2. Zero-shot classifier maps content to predefined educational taxonomy labels.
  3. KeyBERT extracts bottom-up keyphrases as supplementary tags.
  4. Summarizer generates a concise 2-sentence executive summary.
  5. A merge function deduplicates, scores, and ranks the final tag set.

All models are loaded ONCE at module import time (lazy singleton pattern) and
reused across all requests — this avoids multi-second model load latency per call.
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from backend.config import (
    CANDIDATE_LABELS,
    EMBEDDING_MODEL,
    KEYBERT_NGRAM_RANGE,
    KEYBERT_TOP_N,
    MAX_TAGS,
    TAG_CONFIDENCE_THRESHOLD,
    SUMMARIZATION_MODEL,
    ZERO_SHOT_MODEL,
)

logger = logging.getLogger(__name__)

# ─── Lazy Singleton Model Storage ─────────────────────────────────────────────
_sentence_model = None
_zero_shot_pipeline = None
_keybert_model = None
_summarization_pipeline = None


# ═══════════════════════════════════════════════════════════════════════════════
# Model Loaders (Cached Singletons)
# ═══════════════════════════════════════════════════════════════════════════════

def get_sentence_model():
    """
    Load and cache the SentenceTransformer model.
    all-MiniLM-L6-v2 produces 384-dimensional L2-normalized embeddings
    that are ideal for cosine similarity with FAISS IndexFlatIP.
    """
    global _sentence_model
    if _sentence_model is None:
        logger.info(f"Loading sentence transformer: {EMBEDDING_MODEL}")
        from sentence_transformers import SentenceTransformer
        _sentence_model = SentenceTransformer(EMBEDDING_MODEL)
        logger.info("Sentence transformer loaded.")
    return _sentence_model


def get_zero_shot_pipeline():
    """
    Load and cache the zero-shot NLI classification pipeline.
    Uses cross-encoder/nli-MiniLM2-L6-H768 — scores (text, label) pairs
    with a softmax over entailment/contradiction logits.
    """
    global _zero_shot_pipeline
    if _zero_shot_pipeline is None:
        logger.info(f"Loading zero-shot pipeline: {ZERO_SHOT_MODEL}")
        from transformers import pipeline
        _zero_shot_pipeline = pipeline(
            "zero-shot-classification",
            model=ZERO_SHOT_MODEL,
            device=-1,  # CPU; set to 0 for CUDA GPU
        )
        logger.info("Zero-shot pipeline loaded.")
    return _zero_shot_pipeline


def get_keybert_model():
    """
    Load and cache the KeyBERT model.
    Reuses the already-loaded sentence model to avoid double memory usage.
    Max Marginal Relevance (MMR) is applied for diverse keyphrase selection.
    """
    global _keybert_model
    if _keybert_model is None:
        logger.info("Loading KeyBERT model...")
        from keybert import KeyBERT
        _keybert_model = KeyBERT(model=get_sentence_model())
        logger.info("KeyBERT model loaded.")
    return _keybert_model


def get_summarization_pipeline():
    """
    Load and cache the abstractive summarization pipeline.

    Model: sshleifer/distilbart-cnn-12-6
      - Distilled version of BART fine-tuned on CNN/DailyMail summarization
      - ~306MB — much lighter than full BART-large
      - Produces clean, extractive-style abstractive summaries

    The pipeline is truncated to max_length=142 tokens (~2 sentences),
    enforcing the 'executive summary' constraint.
    """
    global _summarization_pipeline
    if _summarization_pipeline is None:
        logger.info(f"Loading summarization pipeline: {SUMMARIZATION_MODEL}")
        from transformers import pipeline
        _summarization_pipeline = pipeline(
            "summarization",
            model=SUMMARIZATION_MODEL,
            device=-1,       # CPU; set to 0 for CUDA GPU
            truncation=True, # Silently truncate long inputs to model max
        )
        logger.info("Summarization pipeline loaded.")
    return _summarization_pipeline


def preload_all_models() -> None:
    """
    Pre-warm all models at application startup.
    Calling this in the FastAPI lifespan ensures the first API request
    does not suffer a cold-start delay of 30-60 seconds.
    """
    logger.info("Pre-warming all NLP models...")
    get_sentence_model()
    get_zero_shot_pipeline()
    get_keybert_model()
    get_summarization_pipeline()
    logger.info("All NLP models ready.")


# ═══════════════════════════════════════════════════════════════════════════════
# Embedding
# ═══════════════════════════════════════════════════════════════════════════════

def embed_text(text: str) -> np.ndarray:
    """
    Generate a normalized 384-dim sentence embedding for the given text.

    The embedding is L2-normalized so that:
        dot_product(a, b) == cosine_similarity(a, b) ∈ [-1, 1]
    This is required for FAISS IndexFlatIP to return cosine similarity scores.

    Args:
        text: Input text (title + content concatenated by the caller)
    Returns:
        float32 numpy array of shape (384,)
    """
    model = get_sentence_model()
    embedding: np.ndarray = model.encode(
        text,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return embedding.astype(np.float32)


def embed_batch(texts: List[str]) -> np.ndarray:
    """
    Batch-encode multiple texts efficiently.

    Returns:
        float32 numpy array of shape (N, 384)
    """
    model = get_sentence_model()
    embeddings: np.ndarray = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
        batch_size=32,
    )
    return embeddings.astype(np.float32)


# ═══════════════════════════════════════════════════════════════════════════════
# Zero-Shot Taxonomy Tagging
# ═══════════════════════════════════════════════════════════════════════════════

def run_zero_shot_tagging(
    text: str,
    candidate_labels: List[str] = CANDIDATE_LABELS,
    threshold: float = TAG_CONFIDENCE_THRESHOLD,
) -> Dict[str, float]:
    """
    Run zero-shot classification to map text to educational taxonomy labels.

    The NLI model scores each (text, label) pair as:
        P(entailment) — probability that the text is about the label topic
    Labels with scores below `threshold` are filtered out.

    Args:
        text: Input text (truncated to avoid token limit issues)
        candidate_labels: List of possible topic labels
        threshold: Minimum confidence score to include a tag

    Returns:
        Dict mapping label → confidence score for all labels above threshold
    """
    pipeline = get_zero_shot_pipeline()
    truncated_text = text[:2048] if len(text) > 2048 else text

    try:
        result = pipeline(
            truncated_text,
            candidate_labels=candidate_labels,
            multi_label=True,
        )
        scores: Dict[str, float] = {
            label: round(score, 4)
            for label, score in zip(result["labels"], result["scores"])
            if score >= threshold
        }
        return scores
    except Exception as e:
        logger.error(f"Zero-shot classification failed: {e}")
        return {}


# ═══════════════════════════════════════════════════════════════════════════════
# KeyBERT Keyphrase Extraction
# ═══════════════════════════════════════════════════════════════════════════════

def run_keybert_extraction(
    text: str,
    top_n: int = KEYBERT_TOP_N,
    ngram_range: Tuple[int, int] = KEYBERT_NGRAM_RANGE,
) -> List[str]:
    """
    Extract bottom-up keyphrases from text using KeyBERT.

    Algorithm:
      1. Document embedding D = embed(full_text)
      2. Candidate phrase embeddings C_i = embed(phrase_i) for all n-gram candidates
      3. Score_i = cosine_similarity(D, C_i)
      4. Max Marginal Relevance (MMR) reranks for relevance + diversity

    Args:
        text: Full article text
        top_n: Maximum keyphrases to return
        ngram_range: (min, max) n-gram lengths for candidates

    Returns:
        List of keyphrase strings (title-cased for consistency)
    """
    kw_model = get_keybert_model()
    try:
        keywords = kw_model.extract_keywords(
            text,
            keyphrase_ngram_range=ngram_range,
            stop_words="english",
            top_n=top_n,
            use_mmr=True,
            diversity=0.5,
        )
        return [phrase.title() for phrase, _score in keywords]
    except Exception as e:
        logger.error(f"KeyBERT extraction failed: {e}")
        return []


# ═══════════════════════════════════════════════════════════════════════════════
# Executive Summary Generation
# ═══════════════════════════════════════════════════════════════════════════════

def generate_executive_summary(text: str, title: str = "") -> str:
    """
    Generate a concise 2-sentence executive summary of educational content
    using the DistilBART CNN summarization model.

    Constraints:
      - min_length=40 tokens ensures substance (prevents trivial 5-word summaries)
      - max_length=142 tokens ≈ 2 complete sentences
      - no_repeat_ngram_size=3 prevents repetitive phrasing
      - early_stopping=True halts at the first complete sentence boundary

    Args:
        text: Article body content
        title: Optional title prepended for context

    Returns:
        A clean 2-sentence summary string, or a fallback excerpt on failure.
    """
    summarizer = get_summarization_pipeline()

    # Prepend title for better topical grounding
    full_input = f"{title}. {text}" if title else text

    # DistilBART has a 1024-token limit — truncate at ~3500 chars to be safe
    truncated = full_input[:3500] if len(full_input) > 3500 else full_input

    # Minimum viable input: if content is very short, return it directly
    if len(truncated.split()) < 30:
        return truncated.strip()

    try:
        result = summarizer(
            truncated,
            min_length=40,
            max_length=142,
            no_repeat_ngram_size=3,
            early_stopping=True,
            do_sample=False,   # Deterministic (greedy/beam search)
            num_beams=4,       # Beam search for quality over speed
        )
        summary: str = result[0]["summary_text"].strip()

        # Post-process: ensure summary ends with proper punctuation
        if summary and summary[-1] not in ".!?":
            summary += "."

        return summary

    except Exception as e:
        logger.error(f"Summarization failed: {e}")
        # Graceful fallback: return first 2 sentences of original text
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        fallback = " ".join(sentences[:2])
        return fallback[:280] if fallback else "Summary unavailable."


# ═══════════════════════════════════════════════════════════════════════════════
# Tag Fusion — Merge Zero-Shot + KeyBERT Results
# ═══════════════════════════════════════════════════════════════════════════════

def _clean_tag(tag: str) -> str:
    """Normalize a tag string: strip whitespace, title-case."""
    return re.sub(r"\s+", " ", tag.strip()).title()


def merge_and_rank_tags(
    zero_shot_scores: Dict[str, float],
    keybert_phrases: List[str],
    max_tags: int = MAX_TAGS,
) -> Tuple[List[str], Dict[str, float]]:
    """
    Merge taxonomy labels (zero-shot) and keyphrases (KeyBERT) into a single
    ranked tag list.

    Strategy:
      - Zero-shot tags have explicit confidence scores → sort descending
      - KeyBERT phrases have implicit score 0.5 (medium priority)
      - Deduplicate by normalized lowercased form
      - Return top `max_tags` combined results

    Args:
        zero_shot_scores: {label: score} from zero-shot classification
        keybert_phrases: List of extracted keyphrases from KeyBERT
        max_tags: Maximum number of final tags

    Returns:
        Tuple of (final_tags_list, combined_scores_dict)
    """
    merged: Dict[str, float] = {}

    for label, score in sorted(zero_shot_scores.items(), key=lambda x: -x[1]):
        key = _clean_tag(label)
        merged[key] = score

    existing_lower = {k.lower() for k in merged}
    for phrase in keybert_phrases:
        clean = _clean_tag(phrase)
        if clean.lower() not in existing_lower and len(merged) < max_tags * 2:
            merged[clean] = 0.5
            existing_lower.add(clean.lower())

    ranked = sorted(merged.items(), key=lambda x: -x[1])[:max_tags]
    final_tags = [tag for tag, _ in ranked]
    final_scores = {tag: score for tag, score in ranked}

    return final_tags, final_scores


# ═══════════════════════════════════════════════════════════════════════════════
# Main Public Interface
# ═══════════════════════════════════════════════════════════════════════════════

def analyze_content(
    title: str,
    content: str,
    generate_summary: bool = True,
) -> Dict:
    """
    Full NLP pipeline: embed + tag + summarize + merge.

    This is the single entry point called by the FastAPI endpoints and
    background task workers. Returns everything needed to populate
    a TagResponse and persist an Article record.

    Args:
        title: Article title
        content: Article body text
        generate_summary: Whether to run the summarization model

    Returns:
        Dict with keys:
            embedding         — float32 np.ndarray (384,)
            zero_shot_scores  — Dict[str, float]
            keybert_phrases   — List[str]
            combined_tags     — List[str]
            tag_scores        — Dict[str, float]
            executive_summary — str
    """
    full_text = f"{title}. {content}" if title else content

    # Step 1: Semantic embedding (used for FAISS indexing)
    embedding = embed_text(full_text)

    # Step 2: Zero-shot taxonomy tagging (top-down)
    zero_shot_scores = run_zero_shot_tagging(full_text)

    # Step 3: KeyBERT keyphrase extraction (bottom-up)
    keybert_phrases = run_keybert_extraction(content)

    # Step 4: Merge and rank all tags with deduplication
    combined_tags, tag_scores = merge_and_rank_tags(zero_shot_scores, keybert_phrases)

    # Step 5: Generative executive summary
    executive_summary = ""
    if generate_summary:
        executive_summary = generate_executive_summary(content, title=title)

    return {
        "embedding": embedding,
        "zero_shot_scores": zero_shot_scores,
        "keybert_phrases": keybert_phrases,
        "combined_tags": combined_tags,
        "tag_scores": tag_scores,
        "executive_summary": executive_summary,
    }
