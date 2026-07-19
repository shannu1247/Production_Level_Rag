"""
Custom exception hierarchy for the RAG application.

All application-specific errors inherit from RAGBaseError,
making it easy to catch "any RAG error" at API boundaries
while still distinguishing specific failure modes.
"""


class RAGBaseError(Exception):
    """Base exception for all RAG application errors."""

    def __init__(self, message: str = "An unexpected error occurred.", details: str | None = None):
        self.message = message
        self.details = details
        super().__init__(self.message)


class DocumentLoadError(RAGBaseError):
    """Raised when a document cannot be loaded or parsed."""

    def __init__(self, file_path: str, reason: str = "Unknown error"):
        self.file_path = file_path
        super().__init__(
            message=f"Failed to load document: {file_path}",
            details=reason,
        )


class IndexingError(RAGBaseError):
    """Raised when document indexing into the vector store fails."""

    def __init__(self, reason: str = "Unknown error"):
        super().__init__(
            message="Failed to index document into vector store.",
            details=reason,
        )


class RetrievalError(RAGBaseError):
    """Raised when document retrieval fails."""

    def __init__(self, query: str, reason: str = "Unknown error"):
        self.query = query
        super().__init__(
            message=f"Failed to retrieve documents for query.",
            details=reason,
        )


class RerankingError(RAGBaseError):
    """Raised when the reranking step fails."""

    def __init__(self, reason: str = "Unknown error"):
        super().__init__(
            message="Failed to rerank retrieved documents.",
            details=reason,
        )


class GenerationError(RAGBaseError):
    """Raised when the LLM fails to generate a response."""

    def __init__(self, reason: str = "Unknown error"):
        super().__init__(
            message="Failed to generate LLM response.",
            details=reason,
        )


class EvaluationError(RAGBaseError):
    """Raised when the evaluation pipeline encounters an error."""

    def __init__(self, reason: str = "Unknown error"):
        super().__init__(
            message="Evaluation pipeline failed.",
            details=reason,
        )


class AuthenticationError(RAGBaseError):
    """Raised when API authentication fails."""

    def __init__(self, reason: str = "Invalid or missing API key"):
        super().__init__(
            message="Authentication failed.",
            details=reason,
        )


class RateLimitError(RAGBaseError):
    """Raised when a client exceeds the rate limit."""

    def __init__(self, retry_after: int = 60):
        self.retry_after = retry_after
        super().__init__(
            message="Rate limit exceeded.",
            details=f"Try again in {retry_after} seconds.",
        )
