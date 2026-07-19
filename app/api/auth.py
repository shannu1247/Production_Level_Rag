"""
API key authentication for the FastAPI REST API.

Keys are configured via the RAG_API_KEYS environment variable
(comma-separated list). When no keys are configured, auth is
disabled — useful for local development.
"""

from fastapi import Security
from fastapi.security import APIKeyHeader

from app.config.settings import RAG_API_KEYS
from app.exceptions import AuthenticationError

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(
    api_key: str | None = Security(_api_key_header),
) -> str:
    """
    FastAPI dependency that validates the X-API-Key header.

    If RAG_API_KEYS is empty (no keys configured), auth is
    bypassed — this allows local development without setting up
    keys. In production, always set RAG_API_KEYS.
    """
    # No keys configured → auth disabled (dev mode)
    if not RAG_API_KEYS:
        return "dev-no-auth"

    if api_key is None:
        raise AuthenticationError("Missing X-API-Key header.")

    if api_key not in RAG_API_KEYS:
        raise AuthenticationError("Invalid API key.")

    return api_key
