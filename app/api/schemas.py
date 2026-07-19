"""
Pydantic v2 schemas for the FastAPI REST API.

Defines request/response models for all API endpoints.
"""

from pydantic import BaseModel, Field


# ============================================================
# Request Models
# ============================================================


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The question to ask about the indexed documents.",
        examples=["What is the main topic of the document?"],
    )


# ============================================================
# Response Models
# ============================================================


class CitationResponse(BaseModel):
    """A single citation in the API response."""

    source: str = Field(..., description="Source document filename.")
    page: int | str = Field(default="Unknown", description="Page number.")


class QueryResponse(BaseModel):
    """Response from the /query endpoint."""

    answer: str = Field(..., description="The generated answer.")
    citations: list[CitationResponse] = Field(
        default_factory=list, description="Source citations."
    )
    metrics: dict = Field(
        default_factory=dict,
        description="Pipeline performance metrics.",
    )


class DocumentUploadResponse(BaseModel):
    """Response from the /documents/upload endpoint."""

    filename: str = Field(..., description="Uploaded filename.")
    message: str = Field(..., description="Status message.")
    chunks_indexed: int = Field(
        default=0, description="Number of chunks indexed."
    )


class DocumentListResponse(BaseModel):
    """Response from the /documents endpoint."""

    total: int = Field(..., description="Total number of indexed chunks.")
    documents: list[str] = Field(
        default_factory=list,
        description="List of unique source document names.",
    )


class HealthResponse(BaseModel):
    """Response from the /health endpoint."""

    status: str = Field(default="healthy", description="Service status.")
    version: str = Field(default="1.0.0", description="API version.")
    components: dict = Field(
        default_factory=dict,
        description="Health status of individual components.",
    )


class ErrorResponse(BaseModel):
    """Standard error response."""

    error: str = Field(..., description="Error type.")
    message: str = Field(..., description="Human-readable error message.")
    details: str | None = Field(
        default=None, description="Additional error details."
    )
