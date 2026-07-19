"""
Tests for CitationService — the component that generates
source citations from retrieved document chunks.

WHY WE TEST THIS:
  Citations tell the user WHERE the answer came from (which file,
  which page). If citations are wrong or duplicated, users lose
  trust in the system. These tests verify:
  - Citations are generated correctly
  - Duplicate citations are removed
  - Missing metadata doesn't crash the system

HOW TO RUN:
  pytest tests/unit/test_citation_service.py -v
"""

from langchain_core.documents import Document

from app.services.citation_service import CitationService


class TestCitationService:
    """Group all CitationService tests together."""

    def test_build_returns_citations(self, sample_documents):
        """
        TEST: Does build() return a list of citation dicts?

        Each citation should have a 'source' (filename) and
        'page' (page number) key.
        """
        citations = CitationService.build(sample_documents)

        # Should return a non-empty list
        assert isinstance(citations, list)
        assert len(citations) > 0

        # Each citation should have the expected keys
        for citation in citations:
            assert "source" in citation
            assert "page" in citation

    def test_duplicate_citations_removed(self):
        """
        TEST: Are duplicate citations deduplicated?

        When the same page from the same document appears in
        multiple retrieved chunks, we should show it only ONCE
        in the citations — not spam the user with repeats.

        Example: If page 5 of "report.pdf" matched 3 different
        chunks, the citation for page 5 should appear only once.
        """
        # Create 3 documents all from the SAME source and page
        docs = [
            Document(
                page_content="Chunk 1 from page 2",
                metadata={"source": "report.pdf", "page": 2},
            ),
            Document(
                page_content="Chunk 2 from page 2",
                metadata={"source": "report.pdf", "page": 2},
            ),
            Document(
                page_content="Chunk 3 from page 2",
                metadata={"source": "report.pdf", "page": 2},
            ),
        ]

        citations = CitationService.build(docs)

        # Should be deduplicated to just 1 citation
        assert len(citations) == 1
        assert citations[0]["source"] == "report.pdf"
        assert citations[0]["page"] == 2

    def test_different_pages_kept_separate(self):
        """
        TEST: Different pages from the same document stay separate.

        If chunks come from page 1 AND page 5, both should appear
        in the citations — they're different locations.
        """
        docs = [
            Document(
                page_content="From page 1",
                metadata={"source": "guide.pdf", "page": 1},
            ),
            Document(
                page_content="From page 5",
                metadata={"source": "guide.pdf", "page": 5},
            ),
        ]

        citations = CitationService.build(docs)

        assert len(citations) == 2

    def test_different_sources_kept_separate(self):
        """
        TEST: Chunks from different files produce separate citations.

        Even if they're from the same page number, different files
        are different sources.
        """
        docs = [
            Document(
                page_content="From file A",
                metadata={"source": "fileA.pdf", "page": 0},
            ),
            Document(
                page_content="From file B",
                metadata={"source": "fileB.pdf", "page": 0},
            ),
        ]

        citations = CitationService.build(docs)

        assert len(citations) == 2
        sources = {c["source"] for c in citations}
        assert "fileA.pdf" in sources
        assert "fileB.pdf" in sources

    def test_empty_documents_returns_empty(self, empty_documents):
        """
        TEST: No documents = no citations.

        Should return an empty list, not crash.
        """
        citations = CitationService.build(empty_documents)

        assert citations == []

    def test_missing_metadata_uses_defaults(self, document_missing_metadata):
        """
        TEST: Documents without source/page metadata don't crash.

        The service should use "Unknown" as a fallback value.
        """
        citations = CitationService.build([document_missing_metadata])

        assert len(citations) == 1
        assert citations[0]["source"] == "Unknown"
        assert citations[0]["page"] == "Unknown"
