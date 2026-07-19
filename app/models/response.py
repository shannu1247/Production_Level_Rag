"""Pydantic model for RAG pipeline responses."""

from pydantic import BaseModel, Field

from app.models.citation import Citation


class PipelineMetrics(BaseModel):
    """Timing and count metadata for a RAG pipeline run."""

    retrieval_time_ms: float = Field(
        default=0.0,
        description="Time spent on retrieval in milliseconds.",
    )
    rerank_time_ms: float = Field(
        default=0.0,
        description="Time spent on reranking in milliseconds.",
    )
    generation_time_ms: float = Field(
        default=0.0,
        description="Time spent on LLM generation in milliseconds.",
    )
    total_time_ms: float = Field(
        default=0.0,
        description="Total pipeline time in milliseconds.",
    )
    chunks_retrieved: int = Field(
        default=0,
        description="Number of chunks retrieved before reranking.",
    )
    chunks_after_rerank: int = Field(
        default=0,
        description="Number of chunks after reranking.",
    )


class RAGResponse(BaseModel):
    """Structured response from the RAG pipeline."""

    answer: str = Field(
        ...,
        description="The generated answer from the LLM.",
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="Source citations for the answer.",
    )
    metrics: PipelineMetrics = Field(
        default_factory=PipelineMetrics,
        description="Performance metrics for the pipeline run.",
    )
