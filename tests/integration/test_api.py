"""
Integration tests for the FastAPI REST API.

WHAT IS TestClient?
  FastAPI provides a TestClient that lets you make fake HTTP
  requests to your API WITHOUT actually starting a server.
  It's like having a mini browser inside your test that
  sends requests and checks responses.

WHY WE TEST THE API:
  The API is the "front door" for external systems. We test:
  - Does the health endpoint work?
  - Does authentication reject bad keys?
  - Do error responses have the right format?
  - Are rate limits enforced?

HOW TO RUN:
  pytest tests/integration/test_api.py -v
"""

from unittest.mock import patch, MagicMock

import pytest
from fastapi.testclient import TestClient

from langchain_core.documents import Document


class TestHealthEndpoint:
    """Tests for GET /api/v1/health — no auth required."""

    def test_health_returns_200(self):
        """
        TEST: Does the health endpoint return 200 OK?

        Health checks are used by load balancers and monitoring
        tools to verify the service is running. It should ALWAYS
        return 200 if the server is up.
        """
        # We need to mock the vectorstore to avoid connecting to real ChromaDB
        with patch("app.api.server.VectorStoreFactory") as mock_factory:
            mock_store = MagicMock()
            mock_store.db.get.return_value = {"ids": ["id1", "id2"]}
            mock_factory.get_vectorstore.return_value = mock_store

            # Import AFTER patching to ensure patches take effect
            from app.api.server import app

            client = TestClient(app)
            response = client.get("/api/v1/health")

        assert response.status_code == 200

    def test_health_response_format(self):
        """
        TEST: Does the health response have the expected fields?

        We check that the response includes status, version,
        and component health information.
        """
        with patch("app.api.server.VectorStoreFactory") as mock_factory:
            mock_store = MagicMock()
            mock_store.db.get.return_value = {"ids": []}
            mock_factory.get_vectorstore.return_value = mock_store

            from app.api.server import app

            client = TestClient(app)
            response = client.get("/api/v1/health")

        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "components" in data


class TestAuthentication:
    """Tests for API key authentication."""

    def test_missing_api_key_returns_401(self):
        """
        TEST: Does a request WITHOUT an API key get rejected?

        When RAG_API_KEYS is configured, all protected endpoints
        should require the X-API-Key header.
        """
        # Set up API keys so auth is enabled
        with patch("app.api.auth.RAG_API_KEYS", ["test-key-123"]):
            from app.api.server import app

            client = TestClient(app, raise_server_exceptions=False)

            # Send request WITHOUT the X-API-Key header
            response = client.post(
                "/api/v1/query",
                json={"question": "What is ML?"},
            )

        assert response.status_code == 401

    def test_invalid_api_key_returns_401(self):
        """
        TEST: Does a request with a WRONG API key get rejected?
        """
        with patch("app.api.auth.RAG_API_KEYS", ["correct-key"]):
            from app.api.server import app

            client = TestClient(app, raise_server_exceptions=False)

            response = client.post(
                "/api/v1/query",
                json={"question": "What is ML?"},
                headers={"X-API-Key": "wrong-key"},
            )

        assert response.status_code == 401

    def test_valid_api_key_passes_auth(self):
        """
        TEST: Does a request with a CORRECT API key pass auth?

        The request might still fail for other reasons (e.g., no
        documents indexed), but it should NOT fail due to auth.
        """
        with patch("app.api.auth.RAG_API_KEYS", ["valid-key-123"]), \
             patch("app.api.server.RAGService") as mock_rag:

            # Mock the RAG service to return a fake answer
            mock_instance = MagicMock()
            mock_instance.ask.return_value = {
                "answer": "Test answer",
                "citations": [],
                "metrics": {},
            }
            mock_rag.return_value = mock_instance

            from app.api.server import app

            client = TestClient(app)

            response = client.post(
                "/api/v1/query",
                json={"question": "What is ML?"},
                headers={"X-API-Key": "valid-key-123"},
            )

        # Should NOT be 401 (auth passed)
        assert response.status_code != 401


class TestQueryEndpoint:
    """Tests for POST /api/v1/query."""

    def test_empty_question_rejected(self):
        """
        TEST: Does an empty question get rejected with 422?

        The QueryRequest schema requires min_length=1. FastAPI
        automatically validates this and returns 422 (Unprocessable
        Entity) for invalid input.
        """
        # Disable auth for this test
        with patch("app.api.auth.RAG_API_KEYS", []):
            from app.api.server import app

            client = TestClient(app)

            response = client.post(
                "/api/v1/query",
                json={"question": ""},
            )

        assert response.status_code == 422

    def test_successful_query(self):
        """
        TEST: Does a valid query return a proper response?

        We mock the RAG service and verify the response format.
        """
        with patch("app.api.auth.RAG_API_KEYS", []), \
             patch("app.api.server.RAGService") as mock_rag:

            mock_instance = MagicMock()
            mock_instance.ask.return_value = {
                "answer": "ML is a subset of AI.",
                "citations": [
                    {"source": "ml.pdf", "page": 0}
                ],
                "metrics": {"total_time_ms": 150.0},
            }
            mock_rag.return_value = mock_instance

            from app.api.server import app

            client = TestClient(app)

            response = client.post(
                "/api/v1/query",
                json={"question": "What is machine learning?"},
            )

        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "citations" in data
        assert "metrics" in data


class TestDocumentUploadEndpoint:
    """Tests for POST /api/v1/documents/upload."""

    def test_unsupported_file_type_rejected(self):
        """
        TEST: Does uploading an unsupported file type get rejected?

        Only PDF, DOCX, and TXT are allowed. Uploading a .jpg
        should return a 400 error with a clear message.
        """
        with patch("app.api.auth.RAG_API_KEYS", []):
            from app.api.server import app

            client = TestClient(app)

            # Create a fake image file upload
            response = client.post(
                "/api/v1/documents/upload",
                files={"file": ("photo.jpg", b"fake image data", "image/jpeg")},
            )

        assert response.status_code == 400
        assert "Unsupported" in response.json().get("message", "")
