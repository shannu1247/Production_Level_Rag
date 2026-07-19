"""
Tests for LoaderFactory — the component that picks the right
document loader based on file extension.

WHY WE TEST THIS:
  The factory pattern is used so the rest of the app doesn't
  need to know HOW to load each file type. It just says
  "give me a loader for this file" and gets the right one.
  If the factory returns the wrong loader, documents won't
  load correctly.

HOW TO RUN:
  pytest tests/unit/test_loaders.py -v
"""

import pytest

from app.loaders.loader_factory import LoaderFactory
from app.loaders.pdf_loader import PDFLoader
from app.loaders.docx_loader import DOCXLoader
from app.loaders.txt_loader import TXTLoader


class TestLoaderFactory:
    """Group all LoaderFactory tests together."""

    def test_pdf_extension_returns_pdf_loader(self):
        """
        TEST: Does ".pdf" give us a PDFLoader?

        The factory should look at the file extension and return
        the correct loader class.
        """
        loader = LoaderFactory.get_loader("document.pdf")

        # isinstance() checks if an object is of a specific class
        assert isinstance(loader, PDFLoader)

    def test_docx_extension_returns_docx_loader(self):
        """
        TEST: Does ".docx" give us a DOCXLoader?
        """
        loader = LoaderFactory.get_loader("document.docx")

        assert isinstance(loader, DOCXLoader)

    def test_txt_extension_returns_txt_loader(self):
        """
        TEST: Does ".txt" give us a TXTLoader?
        """
        loader = LoaderFactory.get_loader("notes.txt")

        assert isinstance(loader, TXTLoader)

    def test_unsupported_extension_raises_error(self):
        """
        TEST: Does an unknown extension raise a ValueError?

        If someone tries to upload a .jpg or .xlsx, we should
        fail clearly with a helpful error message, NOT silently
        return None or crash with a confusing error.

        pytest.raises() is used to check that an exception IS raised.
        The test PASSES if ValueError is raised, FAILS if it's not.
        """
        with pytest.raises(ValueError):
            LoaderFactory.get_loader("image.jpg")

    def test_case_insensitive_extension(self):
        """
        TEST: Does it work with uppercase extensions like ".PDF"?

        Users might upload files with any casing. The factory
        should handle "FILE.PDF" the same as "file.pdf".
        """
        loader = LoaderFactory.get_loader("DOCUMENT.PDF")

        # Should still return a PDFLoader
        assert isinstance(loader, PDFLoader)

    def test_extension_with_path(self):
        """
        TEST: Does it work when the file path includes directories?

        Real file paths look like "/data/raw/report.pdf", not
        just "report.pdf". The factory should extract the extension
        correctly regardless of the path.
        """
        loader = LoaderFactory.get_loader("/some/path/to/file.pdf")

        assert isinstance(loader, PDFLoader)
