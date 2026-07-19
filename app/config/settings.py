"""
Centralized application configuration.

All settings are loaded from environment variables with sensible defaults.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# ============================================================
# Project Paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHROMA_DB_DIR = BASE_DIR / "chroma_db"
LOG_DIR = BASE_DIR / "logs"

# Ensure critical directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Vector Database
# ============================================================

VECTOR_DB = os.getenv("VECTOR_DB", "chroma")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "ask_my_docs")

# ============================================================
# API Keys
# ============================================================

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
COHERE_API_KEY = os.getenv("COHERE_API_KEY")

# ============================================================
# Embedding Settings
# ============================================================

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "embed-english-v3.0")
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "cohere")

# ============================================================
# LLM Settings
# ============================================================

LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash")

# ============================================================
# Chunking
# ============================================================

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "200"))

# ============================================================
# Retrieval
# ============================================================

TOP_K = int(os.getenv("TOP_K", "15"))
RETRIEVAL_TYPE = os.getenv("RETRIEVAL_TYPE", "hybrid")

# ============================================================
# Reranker
# ============================================================

RERANKER_MODEL = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "5"))

# ============================================================
# Evaluation
# ============================================================

EVALUATION_DIR = BASE_DIR / "evaluation"
DATASET_PATH = EVALUATION_DIR / "datasets"
REPORT_DIR = BASE_DIR / "reports"

# ============================================================
# API Settings
# ============================================================

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Comma-separated list of valid API keys for the REST API
RAG_API_KEYS = [
    key.strip()
    for key in os.getenv("RAG_API_KEYS", "").split(",")
    if key.strip()
]

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))

# ============================================================
# Upload Limits
# ============================================================

MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "50"))
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}