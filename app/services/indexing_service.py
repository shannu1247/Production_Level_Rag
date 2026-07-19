"""
Document indexing pipeline.

Handles: validate → load → chunk → store in vector DB.
"""

from pathlib import Path

from app.loaders.loader_factory import LoaderFactory
from app.chunking.text_splitter import TextChunker
from app.vectorstore.vectorstore_factory import VectorStoreFactory
from app.utils.logger import logger
from app.exceptions import DocumentLoadError, IndexingError
from app.config.settings import MAX_UPLOAD_SIZE_MB


class IndexingService:
    """
    Handles complete document indexing pipeline.
    """

    def __init__(self):
        self.chunker = TextChunker()
        self.vector_store = VectorStoreFactory.get_vectorstore()

    def index_document(self, file_path: str) -> int:
        """
        Index a document into the vector store.

        Returns the number of new chunks indexed.
        Raises DocumentLoadError or IndexingError on failure.
        """
        path = Path(file_path)

        # Validate file exists
        if not path.exists():
            raise DocumentLoadError(
                file_path=file_path,
                reason="File does not exist.",
            )

        if not path.is_file():
            raise DocumentLoadError(
                file_path=file_path,
                reason="Path is not a file.",
            )

        # Validate file size
        size_mb = path.stat().st_size / (1024 * 1024)
        if size_mb > MAX_UPLOAD_SIZE_MB:
            raise DocumentLoadError(
                file_path=file_path,
                reason=f"File too large ({size_mb:.1f} MB). Maximum: {MAX_UPLOAD_SIZE_MB} MB.",
            )

        logger.info(f"Indexing document: {file_path} ({size_mb:.1f} MB)")

        # Step 1 : Load Document
        try:
            loader = LoaderFactory.get_loader(file_path)
            documents = loader.load(file_path)
            logger.info(f"Loaded {len(documents)} pages.")
        except Exception as e:
            logger.exception(f"Failed to load document: {e}")
            raise DocumentLoadError(file_path=file_path, reason=str(e))

        if not documents:
            logger.warning("Document loaded but contained no pages.")
            return 0

        # Step 2 : Split into Chunks
        chunks = self.chunker.split_documents(documents)
        logger.info(f"Generated {len(chunks)} chunks.")

        # Step 3 : Index into Vector Store
        try:
            self.vector_store.add_documents(chunks)
            logger.info("Indexing completed successfully.")
        except Exception as e:
            logger.exception(f"Failed to index into vector store: {e}")
            raise IndexingError(reason=str(e))

        return len(chunks)