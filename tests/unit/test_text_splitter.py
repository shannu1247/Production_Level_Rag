"""
Tests for TextChunker — the component that splits documents into
overlapping chunks for embedding and retrieval.

WHY WE TEST THIS:
  If chunks are too big, they won't fit in the LLM's context window.
  If they're too small, they lose meaning. If overlap is wrong,
  we might miss important context that spans two chunks.
  These tests verify the chunker behaves correctly.

HOW TO RUN:
  pytest tests/unit/test_text_splitter.py -v
"""

from langchain_core.documents import Document

from app.chunking.text_splitter import TextChunker


class TestTextChunker:
    """Group all TextChunker tests together."""

    def test_chunker_creates_instance(self):
        """
        TEST: Can we create a TextChunker without errors?

        This is the simplest possible test — just make sure the
        class doesn't crash when you create it. Always start with
        simple tests like this before testing complex behavior.
        """
        chunker = TextChunker()

        # 'assert' checks if something is True.
        # If it's False, the test FAILS.
        assert chunker is not None
        assert chunker.splitter is not None

    def test_chunks_are_created_from_documents(self, sample_documents):
        """
        TEST: Does the chunker actually produce chunks?

        We pass in 5 sample documents and verify we get chunks back.
        The exact number of chunks depends on chunk_size and overlap
        settings, but we should get AT LEAST as many as the input
        (since each small doc becomes at least 1 chunk).
        """
        chunker = TextChunker()

        # split_documents() takes a list of Documents and returns
        # a list of smaller Document chunks
        chunks = chunker.split_documents(sample_documents)

        # We should get at least 1 chunk back
        assert len(chunks) > 0

        # Each chunk should still be a Document object
        for chunk in chunks:
            assert isinstance(chunk, Document)

    def test_empty_input_returns_empty(self):
        """
        TEST: What happens when we pass an empty list?

        Edge case testing is important! Real users might upload
        an empty file. We want the chunker to return an empty
        list, NOT crash with an error.
        """
        chunker = TextChunker()

        chunks = chunker.split_documents([])

        assert chunks == []

    def test_small_document_stays_intact(self):
        """
        TEST: A document smaller than chunk_size should NOT be split.

        If the text fits in one chunk, splitting it would lose
        context. The chunker should return it as a single chunk.
        """
        chunker = TextChunker()

        # This text is much smaller than the default chunk_size (1000 chars)
        small_doc = Document(
            page_content="Hello world. This is a tiny document.",
            metadata={"source": "tiny.pdf", "page": 0},
        )

        chunks = chunker.split_documents([small_doc])

        # Should produce exactly 1 chunk (no splitting needed)
        assert len(chunks) == 1
        assert "Hello world" in chunks[0].page_content

    def test_large_document_gets_split(self):
        """
        TEST: A very large document SHOULD be split into multiple chunks.

        We create a document with 5000 characters (well above the
        default chunk_size of 1000) and verify it gets split.
        """
        chunker = TextChunker()

        # Create a big document by repeating text
        # "word " is 5 chars, so 1000 repetitions = 5000 chars
        big_text = "This is a sentence about machine learning. " * 200
        big_doc = Document(
            page_content=big_text,
            metadata={"source": "big.pdf", "page": 0},
        )

        chunks = chunker.split_documents([big_doc])

        # Should produce more than 1 chunk
        assert len(chunks) > 1

    def test_metadata_is_preserved(self, single_document):
        """
        TEST: After splitting, do chunks keep their original metadata?

        This is critical! When we show citations to users, we need
        to know which file and page each chunk came from. If
        splitting loses this info, citations would break.
        """
        chunker = TextChunker()

        chunks = chunker.split_documents([single_document])

        for chunk in chunks:
            # Each chunk should still know its source file
            assert "source" in chunk.metadata
            assert chunk.metadata["source"] == "python_intro.pdf"
