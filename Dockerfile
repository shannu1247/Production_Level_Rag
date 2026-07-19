# ============================================================
# WHAT IS A DOCKERFILE?
#   A Dockerfile is a recipe for building a "container" — a
#   lightweight, portable package that includes your app and
#   ALL its dependencies. This means anyone can run your app
#   without installing Python, pip packages, etc.
#
# HOW TO BUILD & RUN:
#   docker build -t production-rag .
#   docker run -p 8000:8000 -p 8501:8501 --env-file .env production-rag
# ============================================================

# --- Stage 1: Use a slim Python base image ---
# "slim" variants are smaller (~150MB vs ~1GB), which means
# faster downloads and smaller container sizes.
FROM python:3.11-slim

# --- Set working directory inside the container ---
# All subsequent commands run from this directory
WORKDIR /app

# --- Install system dependencies ---
# Some Python packages (like numpy) need C compilers to build.
# We install them here, then clean up to keep the image small.
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        build-essential \
        && \
    rm -rf /var/lib/apt/lists/*

# --- Copy dependency files FIRST (for caching) ---
# Docker caches each step. By copying requirements.txt first,
# Docker will only re-install packages when requirements.txt
# changes — NOT every time you change your source code.
# This makes rebuilds MUCH faster during development.
COPY requirements.txt .

# --- Install Python dependencies ---
RUN pip install --no-cache-dir -r requirements.txt

# --- Copy the rest of the application code ---
COPY . .

# --- Create directories that the app needs at runtime ---
RUN mkdir -p data/raw logs chroma_db reports evaluation/datasets

# --- Expose ports ---
# 8000 = FastAPI REST API
# 8501 = Streamlit UI
EXPOSE 8000 8501

# --- Health check ---
# Docker will periodically hit this endpoint to check if
# the container is healthy. If it fails, Docker can restart it.
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/api/v1/health')" || exit 1

# --- Default command: run both Streamlit and FastAPI ---
# We use a shell command to start both servers in the background.
# In production, you'd typically use a process manager like
# supervisord, but this works for a demo/portfolio project.
CMD ["sh", "-c", "uvicorn app.api.server:app --host 0.0.0.0 --port 8000 & streamlit run streamlit_app.py --server.port 8501 --server.address 0.0.0.0"]
