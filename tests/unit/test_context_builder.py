"""
Tests for ContextBuilder — the component that takes retrieved
document chunks and formats them into a single text block that
gets sent to the LLM as "context."

WHY WE TEST THIS:
  The context string is what the LLM reads to answer questions.
  If it's formatted badly, the LLM gives bad answers.
  If it's empty when it shouldn't be, the LLM hallucinates.

HOW TO RUN:
  pytest tests/unit/test_context_builder.py -v
"""

from langchain_core.documents import Document

from app.services.context_builder import ContextBuilder


class TestContextBuilder:
    """Group all ContextBuilder tests together."""

    def test_build_with_documents(self, sample_documents):
        """
        TEST: Does build() produce a non-empty context string?

        Given real documents, the context should contain their text.
        """
        context = ContextBuilder.build(sample_documents)

        # Context should be a non-empty string
        assert isinstance(context, str)
        assert len(context) > 0

    def test_build_with_empty_list(self, empty_documents):
        """
        TEST: What happens when there are no documents?

        If retrieval found nothing, the context builder should
        return an empty string — NOT crash. The LLM will then
        say "I don't know" based on the prompt template.
        """
        context = ContextBuilder.build(empty_documents)

        assert context == ""

    def test_context_contains_document_content(self, sample_documents):
        """
        TEST: Does the context actually include the text from our documents?

        We check that key phrases from our sample documents
        appear in the final context string. If they don't,
        the LLM won't have the info it needs.
        """
        context = ContextBuilder.build(sample_documents)

        # Check that content from our documents is present
        assert "Machine learning" in context
        assert "Neural networks" in context
        assert "Deep learning" in context

    def test_context_contains_metadata(self, sample_documents):
        """
        TEST: Does the context include source/page info?

        The prompt template shows the LLM where each chunk came from.
        This helps the LLM attribute its answers to specific pages.
        """
        context = ContextBuilder.build(sample_documents)

        # The context should include source filenames
        assert "ml_guide.pdf" in context

    def test_context_numbers_documents(self, sample_documents):
        """
        TEST: Are documents numbered (Document 1, Document 2, etc.)?

        Numbering helps the LLM distinguish between different chunks
        and reference them clearly in its answer.
        """
        context = ContextBuilder.build(sample_documents)

        assert "Document 1" in context
        assert "Document 2" in context

    def test_single_document_context(self, single_document):
        """
        TEST: Does it work correctly with just one document?

        Edge case: sometimes retrieval only finds one relevant chunk.
        """
        context = ContextBuilder.build([single_document])

        assert "Document 1" in context
        assert "Python" in context
        # Should NOT have Document 2 since we only passed one
        assert "Document 2" not in context

    def test_missing_metadata_handled(self, document_missing_metadata):
        """
        TEST: What if a document has no source or page in metadata?

        Real-world data is messy. Some documents might be loaded
        from sources that don't provide page numbers. The builder
        should handle this gracefully by showing "Unknown" instead
        of crashing.
        """
        context = ContextBuilder.build([document_missing_metadata])

        # Should still produce context without crashing
        assert isinstance(context, str)
        assert len(context) > 0
