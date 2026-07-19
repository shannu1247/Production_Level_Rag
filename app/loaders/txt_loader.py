"""
Plain text document loader.

Loads .txt files using LangChain's TextLoader and returns
a list of LangChain Document objects.
"""

from langchain_community.document_loaders import TextLoader

from app.loaders.base_loader import BaseLoader
from app.utils.logger import logger


class TXTLoader(BaseLoader):
    """Loader for plain text (.txt) files."""

    def load(self, file_path: str):
        try:
            logger.info(f"Loading TXT file: {file_path}")
            loader = TextLoader(file_path)
            documents = loader.load()
            logger.info(
                f"Loaded {len(documents)} documents from TXT successfully."
            )
            return documents
        except Exception as e:
            logger.exception(f"Failed to load TXT: {e}")
            raise