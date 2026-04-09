import logging

logger = logging.getLogger(__name__)

# Mock functions to bypass heavy ML model loading
def preload_all_models():
    logger.info("LITE MODE: Skipping model preloading.")
    return True

def analyze_content(text: str):
    logger.info("LITE MODE: Mock analysis triggered.")
    return {
        "summary": "This is a mock summary. The full AI model is disabled in Lite Mode to ensure system responsiveness.",
        "tags": ["Educational", "Technology", "Lite-Mode"],
        "embedding": [0.1] * 384  # Return a static embedding vector
    }

def get_recommendations(article_id: int):
    logger.info(f"LITE MODE: Mock recommendations for ID {article_id}")
    return [] # Return empty recommendations in lite mode
