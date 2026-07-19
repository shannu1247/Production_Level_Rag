"""
DOCX document loader.

Loads .docx files using Docx2txtLoader and returns
a list of LangChain Document objects (one per page).
"""

from langchain_community.document_loaders import Docx2txtLoader

from app.loaders.base_loader import BaseLoader
from app.utils.logger import logger


class DOCXLoader(BaseLoader):
    """Loader for Microsoft Word (.docx) files."""

    def load(self, file_path: str):
        try:
            logger.info(f"Loading DOCX file: {file_path}")
            loader = Docx2txtLoader(file_path)
            documents = loader.load()
            logger.info(
                f"Loaded {len(documents)} pages from DOCX successfully."
            )
            return documents
        except Exception as e:
            logger.exception(f"Failed to load DOCX: {e}")
            raise