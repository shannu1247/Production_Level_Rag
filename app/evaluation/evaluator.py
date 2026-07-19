"""
RAG Evaluation Pipeline using RAGAS metrics.

Measures retrieval and answer quality across four dimensions:
  - Faithfulness: Does the answer stick to the retrieved context?
  - Answer Relevancy: Is the answer relevant to the question?
  - Context Precision: Are the retrieved chunks actually relevant?
  - Context Recall: Did retrieval find all relevant chunks?

Usage:
    evaluator = RAGEvaluator()
    results = evaluator.evaluate(dataset)
    evaluator.save_report(results, "evaluation_report.json")
"""

import json
import time
from pathlib import Path

from app.config.settings import REPORT_DIR
from app.utils.logger import logger
from app.exceptions import EvaluationError


class RAGEvaluator:
    """
    Evaluates a RAG pipeline using RAGAS metrics.

    Expects a dataset of evaluation samples, each containing:
      - question: The user query
      - ground_truth: The expected correct answer
      - contexts: List of retrieved context strings
      - answer: The generated answer from the pipeline
    """

    def __init__(self):
        self._ragas_available = False
        try:
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            from ragas import evaluate as ragas_evaluate

            self._faithfulness = faithfulness
            self._answer_relevancy = answer_relevancy
            self._context_precision = context_precision
            self._context_recall = context_recall
            self._ragas_evaluate = ragas_evaluate
            self._ragas_available = True
            logger.info("RAGAS metrics loaded successfully.")
        except ImportError:
            logger.warning(
                "RAGAS is not installed. Falling back to basic evaluation metrics. "
                "Install with: pip install ragas"
            )

    def evaluate(self, dataset: list[dict]) -> dict:
        """
        Run evaluation on a dataset.

        Args:
            dataset: List of dicts with keys:
                - question (str)
                - ground_truth (str)
                - contexts (list[str])
                - answer (str)

        Returns:
            Dictionary with per-sample scores and aggregate metrics.
        """
        if not dataset:
            raise EvaluationError(reason="Empty evaluation dataset.")

        logger.info(f"Starting evaluation on {len(dataset)} samples.")
        start_time = time.time()

        if self._ragas_available:
            results = self._evaluate_with_ragas(dataset)
        else:
            results = self._evaluate_basic(dataset)

        elapsed = round(time.time() - start_time, 2)
        results["metadata"] = {
            "num_samples": len(dataset),
            "evaluation_time_seconds": elapsed,
            "engine": "ragas" if self._ragas_available else "basic",
        }

        logger.info(f"Evaluation completed in {elapsed}s.")
        return results

    def _evaluate_with_ragas(self, dataset: list[dict]) -> dict:
        """Run evaluation using RAGAS library."""
        try:
            from datasets import Dataset

            # Convert to HuggingFace Dataset format expected by RAGAS
            hf_dataset = Dataset.from_dict({
                "question": [s["question"] for s in dataset],
                "answer": [s["answer"] for s in dataset],
                "contexts": [s["contexts"] for s in dataset],
                "ground_truth": [s["ground_truth"] for s in dataset],
            })

            result = self._ragas_evaluate(
                hf_dataset,
                metrics=[
                    self._faithfulness,
                    self._answer_relevancy,
                    self._context_precision,
                    self._context_recall,
                ],
            )

            return {
                "aggregate_scores": {
                    "faithfulness": round(result["faithfulness"], 4),
                    "answer_relevancy": round(result["answer_relevancy"], 4),
                    "context_precision": round(result["context_precision"], 4),
                    "context_recall": round(result["context_recall"], 4),
                },
                "per_sample": result.to_pandas().to_dict(orient="records")
                if hasattr(result, "to_pandas")
                else [],
            }

        except Exception as e:
            logger.exception(f"RAGAS evaluation failed: {e}")
            raise EvaluationError(reason=str(e))

    def _evaluate_basic(self, dataset: list[dict]) -> dict:
        """
        Fallback basic evaluation when RAGAS is not installed.

        Computes simple heuristic metrics:
          - answer_length: Average answer length
          - has_answer: Fraction of non-empty answers
          - context_count: Average number of contexts per sample
          - exact_match: Fraction with exact ground_truth match
          - keyword_overlap: Average word overlap between answer and ground_truth
        """
        total = len(dataset)
        answer_lengths = []
        has_answer = 0
        context_counts = []
        exact_matches = 0
        keyword_overlaps = []

        for sample in dataset:
            answer = sample.get("answer", "")
            ground_truth = sample.get("ground_truth", "")
            contexts = sample.get("contexts", [])

            answer_lengths.append(len(answer))
            if answer.strip():
                has_answer += 1
            context_counts.append(len(contexts))

            # Exact match
            if answer.strip().lower() == ground_truth.strip().lower():
                exact_matches += 1

            # Keyword overlap
            answer_words = set(answer.lower().split())
            truth_words = set(ground_truth.lower().split())
            if truth_words:
                overlap = len(answer_words & truth_words) / len(truth_words)
                keyword_overlaps.append(overlap)
            else:
                keyword_overlaps.append(0.0)

        return {
            "aggregate_scores": {
                "avg_answer_length": round(sum(answer_lengths) / total, 1),
                "has_answer_rate": round(has_answer / total, 4),
                "avg_context_count": round(sum(context_counts) / total, 1),
                "exact_match_rate": round(exact_matches / total, 4),
                "avg_keyword_overlap": round(
                    sum(keyword_overlaps) / total, 4
                ),
            },
            "per_sample": [
                {
                    "question": s["question"],
                    "answer_length": len(s.get("answer", "")),
                    "keyword_overlap": keyword_overlaps[i],
                }
                for i, s in enumerate(dataset)
            ],
        }

    @staticmethod
    def save_report(results: dict, filename: str = "evaluation_report.json") -> Path:
        """Save evaluation results to a JSON report file."""
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        report_path = REPORT_DIR / filename

        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=str)

        logger.info(f"Evaluation report saved to {report_path}")
        return report_path
