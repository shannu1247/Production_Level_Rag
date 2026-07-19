"""
Factory for vector store implementations.

Uses a singleton pattern to prevent creating multiple
ChromaDB connections (each opens a separate SQLite lock).
"""

from app.config.settings import VECTOR_DB
from app.vectorstore.chroma_store import ChromaStore


class VectorStoreFactory:
    """
    Factory class for vector databases.

    Returns a singleton instance to avoid multiple concurrent
    connections to the same ChromaDB directory.
    """

    _instance = None

    @staticmethod
    def get_vectorstore():
        if VectorStoreFactory._instance is None:
            if VECTOR_DB.lower() == "chroma":
                VectorStoreFactory._instance = ChromaStore()
            else:
                raise ValueError(
                    f"Unsupported Vector Database : {VECTOR_DB}"
                )

        return VectorStoreFactory._instance