try:
    import fastapi
    print("✅ fastapi installed")
except ImportError:
    print("❌ fastapi MISSING")

try:
    import sentence_transformers
    print("✅ sentence_transformers installed")
except ImportError:
    print("❌ sentence_transformers MISSING")

try:
    import transformers
    print("✅ transformers installed")
except ImportError:
    print("❌ transformers MISSING")

try:
    import torch
    print("✅ torch installed")
except ImportError:
    print("❌ torch MISSING")

try:
    import faiss
    print("✅ faiss installed")
except ImportError:
    print("❌ faiss MISSING")

try:
    import streamlit
    print("✅ streamlit installed")
except ImportError:
    print("❌ streamlit MISSING")
