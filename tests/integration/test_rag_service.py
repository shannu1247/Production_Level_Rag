"""
Integration test for RAGService — tests the complete pipeline
from question to answer, but with MOCKED external services.

WHAT IS AN INTEGRATION TEST?
  Unlike unit tests (which test ONE function in isolation),
  integration tests verify that MULTIPLE components work
  together correctly. Here we test the full RAG pipeline:
    retrieve → rerank → build context → prompt → generate → cite

WHY MOCK?
  The real pipeline calls:
    - ChromaDB (vector database)
    - Cohere (embedding API - costs money!)
    - Gemini (LLM API - costs money!)
    - Cross-encoder model (needs GPU/download)

  Mocking replaces these with fake versions that return
  predetermined responses. This way:
    ✅ Tests are FREE (no API calls)
    ✅ Tests are FAST (no network latency)
    ✅ Tests are RELIABLE (no API outages)
    ✅ Tests are REPEATABLE (same output every time)

HOW TO RUN:
  pytest tests/integration/test_rag_service.py -v
"""

from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document


class TestRAGService:
    """Integration tests for the complete RAG pipeline."""

    def _build_mocked_service(self):
        """
        Create a RAGService with ALL external dependencies mocked.

        We patch the factories BEFORE importing RAGService, so the
        import chain doesn't try to connect to real services like
        ChromaDB or Cohere (which would fail in CI/test environments).
        """
        # Create the mock objects
        # MagicMock() creates a fake object that accepts any method call
        mock_retriever = MagicMock()
        mock_reranker = MagicMock()
        mock_llm = MagicMock()

        # Configure what the mocks return
        fake_docs = [
            Document(
                page_content="Machine learning is a branch of AI.",
                metadata={"source": "ml.pdf", "page": 0},
            ),
            Document(
                page_content="Python is commonly used for ML projects.",
                metadata={"source": "ml.pdf", "page": 1},
            ),
        ]

        # .retrieve() returns our fake documents
        mock_retriever.retrieve.return_value = fake_docs

        # .rerank() returns the same documents (just passes through)
        mock_reranker.rerank.return_value = fake_docs

        # .generate() returns a fake answer string
        mock_llm.generate.return_value = (
            "Machine learning is a branch of AI that uses Python."
        )

        return mock_retriever, mock_reranker, mock_llm, fake_docs

    def test_ask_returns_answer(self):
        """
        TEST: Does ask() return a dictionary with an 'answer' key?

        The most basic integration test — call ask() and verify
        we get something back in the expected format.
        """
        mock_retriever, mock_reranker, mock_llm, _ = self._build_mocked_service()

        # Patch the factories to return our mocks instead of real services
        with patch("app.services.rag_service.RetrievalFactory") as mock_rf, \
             patch("app.services.rag_service.RerankerFactory") as mock_rerf, \
             patch("app.services.rag_service.LLMFactory") as mock_lf:

            mock_rf.get_retriever.return_value = mock_retriever
            mock_rerf.get_reranker.return_value = mock_reranker
            mock_lf.get_llm.return_value = mock_llm

            from app.services.rag_service import RAGService
            service = RAGService()
            result = service.ask("What is machine learning?")

        assert "answer" in result
        assert isinstance(result["answer"], str)
        assert len(result["answer"]) > 0

    def test_ask_returns_citations(self):
        """
        TEST: Does ask() include citations in the response?

        Every answer should be traceable back to source documents.
        """
        mock_retriever, mock_reranker, mock_llm, _ = self._build_mocked_service()

        with patch("app.services.rag_service.RetrievalFactory") as mock_rf, \
             patch("app.services.rag_service.RerankerFactory") as mock_rerf, \
             patch("app.services.rag_service.LLMFactory") as mock_lf:

            mock_rf.get_retriever.return_value = mock_retriever
            mock_rerf.get_reranker.return_value = mock_reranker
            mock_lf.get_llm.return_value = mock_llm

            from app.services.rag_service import RAGService
            service = RAGService()
            result = service.ask("What is machine learning?")

        assert "citations" in result
        assert isinstance(result["citations"], list)
        assert len(result["citations"]) > 0

    def test_ask_returns_metrics(self):
        """
        TEST: Does ask() include performance metrics?

        The pipeline should track how long each step takes.
        This helps identify bottlenecks in production.
        """
        mock_retriever, mock_reranker, mock_llm, _ = self._build_mocked_service()

        with patch("app.services.rag_service.RetrievalFactory") as mock_rf, \
             patch("app.services.rag_service.RerankerFactory") as mock_rerf, \
             patch("app.services.rag_service.LLMFactory") as mock_lf:

            mock_rf.get_retriever.return_value = mock_retriever
            mock_rerf.get_reranker.return_value = mock_reranker
            mock_lf.get_llm.return_value = mock_llm

            from app.services.rag_service import RAGService
            service = RAGService()
            result = service.ask("What is machine learning?")

        assert "metrics" in result
        metrics = result["metrics"]

        # Check that timing metrics exist
        assert "retrieval_time_ms" in metrics
        assert "rerank_time_ms" in metrics
        assert "generation_time_ms" in metrics
        assert "total_time_ms" in metrics

        # All times should be non-negative numbers
        assert metrics["total_time_ms"] >= 0

    def test_pipeline_calls_all_components(self):
        """
        TEST: Does the pipeline actually call every component?

        This verifies that the RAGService correctly orchestrates
        all steps. If any step is skipped (e.g., reranking),
        this test would catch it.

        We check that each mock's method was called at least once.
        """
        mock_retriever, mock_reranker, mock_llm, _ = self._build_mocked_service()

        with patch("app.services.rag_service.RetrievalFactory") as mock_rf, \
             patch("app.services.rag_service.RerankerFactory") as mock_rerf, \
             patch("app.services.rag_service.LLMFactory") as mock_lf:

            mock_rf.get_retriever.return_value = mock_retriever
            mock_rerf.get_reranker.return_value = mock_reranker
            mock_lf.get_llm.return_value = mock_llm

            from app.services.rag_service import RAGService
            service = RAGService()
            service.ask("test question")

        # Verify each component was called
        # .assert_called_once() fails if the method was NOT called
        mock_retriever.retrieve.assert_called_once()
        mock_reranker.rerank.assert_called_once()
        mock_llm.generate.assert_called_once()
