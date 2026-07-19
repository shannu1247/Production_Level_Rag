"""
Complete RAG Pipeline.

Orchestrates: retrieve → rerank → build context → prompt → generate → cite.
Each step is instrumented with timing and wrapped in error handling.
"""

import time

from app.retriever.retrieval_factory import RetrievalFactory
from app.reranker.reranker_factory import RerankerFactory
from app.services.context_builder import ContextBuilder
from app.prompts.rag_prompt import RAG_PROMPT
from app.llm.llm_factory import LLMFactory
from app.services.citation_service import CitationService
from app.utils.logger import logger
from app.exceptions import (
    RetrievalError,
    RerankingError,
    GenerationError,
)


class RAGService:
    """
    Complete RAG Pipeline.
    """

    def __init__(self):
        self.retriever = RetrievalFactory.get_retriever()
        self.reranker = RerankerFactory.get_reranker()
        self.llm = LLMFactory.get_llm()

    def ask(self, question: str) -> dict:
        logger.info(f"Question : {question}")

        pipeline_start = time.time()
        metrics = {}

        # Step 1 : Retrieve
        try:
            t0 = time.time()
            retrieved_docs = self.retriever.retrieve(question)
            metrics["retrieval_time_ms"] = round((time.time() - t0) * 1000, 1)
            metrics["chunks_retrieved"] = len(retrieved_docs)
            logger.info(
                f"Retrieved {len(retrieved_docs)} chunks in {metrics['retrieval_time_ms']}ms"
            )
        except Exception as e:
            logger.exception(f"Retrieval failed: {e}")
            raise RetrievalError(query=question, reason=str(e))

        # Step 2 : Rerank
        try:
            t0 = time.time()
            reranked_docs = self.reranker.rerank(
                query=question, documents=retrieved_docs
            )
            metrics["rerank_time_ms"] = round((time.time() - t0) * 1000, 1)
            metrics["chunks_after_rerank"] = len(reranked_docs)
            logger.info(
                f"Reranked to {len(reranked_docs)} chunks in {metrics['rerank_time_ms']}ms"
            )
        except Exception as e:
            logger.exception(f"Reranking failed: {e}")
            raise RerankingError(reason=str(e))

        # Step 3 : Build Context
        context = ContextBuilder.build(reranked_docs)

        # Step 4 : Build Prompt
        prompt = RAG_PROMPT.format(
            context=context, question=question
        )

        # Step 5 : Generate Answer
        try:
            t0 = time.time()
            answer = self.llm.generate(prompt)
            metrics["generation_time_ms"] = round((time.time() - t0) * 1000, 1)
            logger.info(
                f"Generated answer in {metrics['generation_time_ms']}ms"
            )
        except Exception as e:
            logger.exception(f"Generation failed: {e}")
            raise GenerationError(reason=str(e))

        # Step 6 : Build Citations
        citations = CitationService.build(reranked_docs)

        metrics["total_time_ms"] = round(
            (time.time() - pipeline_start) * 1000, 1
        )

        logger.info(
            f"Pipeline completed in {metrics['total_time_ms']}ms"
        )

        return {
            "answer": answer,
            "citations": citations,
            "metrics": metrics,
        }