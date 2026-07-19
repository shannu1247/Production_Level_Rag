"""
Tests for generate_chunk_id() — the function that creates a unique,
deterministic ID for each document chunk.

WHY WE TEST THIS:
  IDs are used to prevent duplicate chunks in the vector database.
  If the same chunk is uploaded twice, the ID should be the same
  (so we skip it). If two DIFFERENT chunks get the same ID,
  one would overwrite the other (data loss!).

  "Deterministic" means: same input → always the same output.
  This is important because we need consistent IDs across
  different runs of the application.

HOW TO RUN:
  pytest tests/unit/test_id_generator.py -v
"""

from langchain_core.documents import Document

from app.utils.id_generator import generate_chunk_id


class TestIDGenerator:
    """Group all ID generator tests together."""

    def test_returns_string(self, single_document):
        """
        TEST: Does generate_chunk_id() return a string?

        IDs should be strings (specifically SHA-256 hex digests).
        """
        chunk_id = generate_chunk_id(single_document, chunk_index=0)

        assert isinstance(chunk_id, str)
        assert len(chunk_id) > 0

    def test_deterministic_output(self, single_document):
        """
        TEST: Same input → same output (deterministic).

        If we call the function twice with the exact same document
        and index, we should get the EXACT same ID. This is what
        prevents duplicate indexing.
        """
        id_1 = generate_chunk_id(single_document, chunk_index=0)
        id_2 = generate_chunk_id(single_document, chunk_index=0)

        assert id_1 == id_2

    def test_different_index_different_id(self, single_document):
        """
        TEST: Different chunk_index → different ID.

        Even if two chunks have the same text and metadata, their
        position (index) in the document makes them distinct.
        """
        id_0 = generate_chunk_id(single_document, chunk_index=0)
        id_1 = generate_chunk_id(single_document, chunk_index=1)

        # Different indices should produce different IDs
        assert id_0 != id_1

    def test_different_content_different_id(self):
        """
        TEST: Different text content → different ID.

        Two chunks with different text should never share an ID.
        """
        doc_a = Document(
            page_content="Content A",
            metadata={"source": "test.pdf", "page": 0},
        )
        doc_b = Document(
            page_content="Content B",
            metadata={"source": "test.pdf", "page": 0},
        )

        id_a = generate_chunk_id(doc_a, chunk_index=0)
        id_b = generate_chunk_id(doc_b, chunk_index=0)

        assert id_a != id_b

    def test_different_source_different_id(self):
        """
        TEST: Same text but different source file → different ID.

        The same paragraph might appear in two different PDFs.
        They should be treated as separate chunks.
        """
        doc_a = Document(
            page_content="Identical text",
            metadata={"source": "file_a.pdf", "page": 0},
        )
        doc_b = Document(
            page_content="Identical text",
            metadata={"source": "file_b.pdf", "page": 0},
        )

        id_a = generate_chunk_id(doc_a, chunk_index=0)
        id_b = generate_chunk_id(doc_b, chunk_index=0)

        assert id_a != id_b

    def test_sha256_format(self, single_document):
        """
        TEST: Is the ID a valid SHA-256 hash?

        SHA-256 produces a 64-character hexadecimal string.
        We verify the length and that it only contains hex chars.
        """
        chunk_id = generate_chunk_id(single_document, chunk_index=0)

        # SHA-256 hex digest is exactly 64 characters
        assert len(chunk_id) == 64

        # Should only contain hexadecimal characters (0-9, a-f)
        assert all(c in "0123456789abcdef" for c in chunk_id)
