"""
FastAPI REST API server for the RAG application.

Provides programmatic access to the RAG pipeline with:
- API key authentication
- Rate limiting
- Structured error responses
- Request ID tracing
- CORS support
"""

import shutil
import time
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, Request, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.auth import require_api_key
from app.api.rate_limiter import rate_limiter
from app.api.schemas import (
    DocumentListResponse,
    DocumentUploadResponse,
    ErrorResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
)
from app.config.settings import (
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_SIZE_MB,
    RAW_DATA_DIR,
)
from app.exceptions import (
    AuthenticationError,
    RAGBaseError,
    RateLimitError,
)
from app.services.indexing_service import IndexingService
from app.services.rag_service import RAGService
from app.utils.logger import logger
from app.vectorstore.vectorstore_factory import VectorStoreFactory

# ============================================================
# Application
# ============================================================

app = FastAPI(
    title="Production-Level RAG API",
    description="REST API for Retrieval-Augmented Generation with hybrid search, reranking, and Gemini.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ============================================================
# CORS
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# Request ID Middleware
# ============================================================


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Attach a unique request ID to every request for tracing."""
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    start_time = time.time()
    response = await call_next(request)
    duration_ms = (time.time() - start_time) * 1000

    response.headers["X-Request-ID"] = request_id
    logger.info(
        f"{request.method} {request.url.path} — {response.status_code} — {duration_ms:.1f}ms — {request_id}"
    )
    return response


# ============================================================
# Exception Handlers
# ============================================================


@app.exception_handler(AuthenticationError)
async def auth_error_handler(request: Request, exc: AuthenticationError):
    return JSONResponse(
        status_code=401,
        content=ErrorResponse(
            error="AuthenticationError",
            message=exc.message,
            details=exc.details,
        ).model_dump(),
    )


@app.exception_handler(RateLimitError)
async def rate_limit_handler(request: Request, exc: RateLimitError):
    return JSONResponse(
        status_code=429,
        content=ErrorResponse(
            error="RateLimitError",
            message=exc.message,
            details=exc.details,
        ).model_dump(),
        headers={"Retry-After": str(exc.retry_after)},
    )


@app.exception_handler(RAGBaseError)
async def rag_error_handler(request: Request, exc: RAGBaseError):
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error=type(exc).__name__,
            message=exc.message,
            details=exc.details,
        ).model_dump(),
    )


# ============================================================
# Health Check (no auth required)
# ============================================================


@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
)
async def health_check():
    """Check service health and component status."""
    components = {}

    # Check vector store
    try:
        vectorstore = VectorStoreFactory.get_vectorstore()
        doc_count = len(vectorstore.db.get()["ids"])
        components["vectorstore"] = {
            "status": "healthy",
            "indexed_chunks": doc_count,
        }
    except Exception as e:
        components["vectorstore"] = {
            "status": "unhealthy",
            "error": str(e),
        }

    return HealthResponse(
        status="healthy",
        version="1.0.0",
        components=components,
    )


# ============================================================
# Query (auth + rate limited)
# ============================================================


@app.post(
    "/api/v1/query",
    response_model=QueryResponse,
    responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}},
    tags=["RAG"],
    summary="Ask a question about indexed documents",
)
async def query_documents(
    body: QueryRequest,
    api_key: str = Depends(require_api_key),
):
    """Run the full RAG pipeline: retrieve → rerank → generate."""
    rate_limiter.check(api_key)

    logger.info(f"API query from key='{api_key[:8]}…': {body.question[:80]}")

    rag = RAGService()
    response = rag.ask(body.question)

    return QueryResponse(
        answer=response["answer"],
        citations=[
            {"source": c["source"], "page": c["page"]}
            for c in response.get("citations", [])
        ],
        metrics=response.get("metrics", {}),
    )


# ============================================================
# Document Upload (auth + rate limited)
# ============================================================


@app.post(
    "/api/v1/documents/upload",
    response_model=DocumentUploadResponse,
    responses={401: {"model": ErrorResponse}, 429: {"model": ErrorResponse}},
    tags=["Documents"],
    summary="Upload and index a document",
)
async def upload_document(
    file: UploadFile = File(...),
    api_key: str = Depends(require_api_key),
):
    """Upload a document (PDF, DOCX, TXT) and index it into the vector store."""
    rate_limiter.check(api_key)

    # Validate extension
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error="ValidationError",
                message=f"Unsupported file type: {suffix}",
                details=f"Allowed types: {', '.join(ALLOWED_EXTENSIONS)}",
            ).model_dump(),
        )

    # Validate size
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > MAX_UPLOAD_SIZE_MB:
        return JSONResponse(
            status_code=400,
            content=ErrorResponse(
                error="ValidationError",
                message=f"File too large: {size_mb:.1f} MB",
                details=f"Maximum allowed size: {MAX_UPLOAD_SIZE_MB} MB",
            ).model_dump(),
        )

    # Save file
    save_path = RAW_DATA_DIR / file.filename
    with open(save_path, "wb") as f:
        f.write(contents)

    logger.info(f"Uploaded {file.filename} ({size_mb:.1f} MB)")

    # Index
    indexer = IndexingService()
    indexer.index_document(str(save_path))

    return DocumentUploadResponse(
        filename=file.filename,
        message="Document uploaded and indexed successfully.",
    )


# ============================================================
# List Documents (auth)
# ============================================================


@app.get(
    "/api/v1/documents",
    response_model=DocumentListResponse,
    responses={401: {"model": ErrorResponse}},
    tags=["Documents"],
    summary="List indexed documents",
)
async def list_documents(
    api_key: str = Depends(require_api_key),
):
    """Return a summary of all indexed documents in the vector store."""
    vectorstore = VectorStoreFactory.get_vectorstore()
    data = vectorstore.db.get(include=["metadatas"])

    metadatas = data.get("metadatas") or []
    sources = set()
    for meta in metadatas:
        if meta and "source" in meta:
            sources.add(Path(meta["source"]).name)

    return DocumentListResponse(
        total=len(data.get("ids", [])),
        documents=sorted(sources),
    )


# ============================================================
# Clear Documents (auth)
# ============================================================


@app.delete(
    "/api/v1/documents",
    responses={401: {"model": ErrorResponse}},
    tags=["Documents"],
    summary="Clear all indexed documents",
)
async def clear_documents(
    api_key: str = Depends(require_api_key),
):
    """Delete all documents from the vector store."""
    vectorstore = VectorStoreFactory.get_vectorstore()
    vectorstore.clear()

    # Also clean uploaded files
    if RAW_DATA_DIR.exists():
        for f in RAW_DATA_DIR.iterdir():
            if f.is_file():
                f.unlink()

    logger.info("Knowledge base cleared via API.")
    return {"message": "Knowledge base cleared successfully."}
