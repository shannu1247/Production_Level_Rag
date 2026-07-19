"""
Shared test fixtures for the RAG test suite.

WHAT ARE FIXTURES?
  Fixtures are reusable "setup helpers" that pytest automatically
  provides to your test functions. Instead of repeating setup code
  in every test, you define it once here and pytest injects it
  wherever needed.

HOW TO USE:
  Any test function that has a parameter matching a fixture name
  (e.g., `sample_documents`) will automatically receive the
  fixture's return value. No imports needed — pytest discovers
  this file automatically.
"""

import pytest
from langchain_core.documents import Document


# ============================================================
# Sample Documents
# ============================================================
# These fake documents simulate what you'd get after loading
# and chunking a real PDF. We use them across multiple tests
# so we don't need real files or API calls.


@pytest.fixture
def sample_documents():
    """
    Create a list of fake LangChain Document objects.

    Each Document has:
      - page_content: the actual text of the chunk
      - metadata: info about where this chunk came from
        (source file and page number)
    """
    return [
        Document(
            page_content="Machine learning is a subset of artificial intelligence "
            "that focuses on building systems that learn from data.",
            metadata={"source": "ml_guide.pdf", "page": 0},
        ),
        Document(
            page_content="Neural networks are computing systems inspired by "
            "biological neural networks in the human brain.",
            metadata={"source": "ml_guide.pdf", "page": 1},
        ),
        Document(
            page_content="Deep learning uses multiple layers of neural networks "
            "to progressively extract higher-level features from raw input.",
            metadata={"source": "ml_guide.pdf", "page": 2},
        ),
        Document(
            page_content="Supervised learning requires labeled training data, "
            "while unsupervised learning finds patterns without labels.",
            metadata={"source": "ml_guide.pdf", "page": 3},
        ),
        Document(
            page_content="Transfer learning allows a model trained on one task "
            "to be reused on a different but related task.",
            metadata={"source": "advanced_ml.pdf", "page": 0},
        ),
    ]


@pytest.fixture
def single_document():
    """A single Document — useful for testing simple cases."""
    return Document(
        page_content="Python is a popular programming language for data science.",
        metadata={"source": "python_intro.pdf", "page": 0},
    )


@pytest.fixture
def empty_documents():
    """An empty list — useful for testing edge cases."""
    return []


@pytest.fixture
def document_missing_metadata():
    """
    A Document with NO metadata at all.

    This tests that our code handles missing metadata gracefully
    instead of crashing with a KeyError.
    """
    return Document(
        page_content="Some text without any metadata.",
        metadata={},
    )
