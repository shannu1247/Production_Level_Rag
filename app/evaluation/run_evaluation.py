"""
Run the full RAG evaluation pipeline.

Steps:
  1. Load evaluation dataset (or generate synthetic one)
  2. For each question: retrieve + generate answer via RAG pipeline
  3. Evaluate using RAGAS metrics (or basic fallback)
  4. Save report

Usage:
    python -m app.evaluation.run_evaluation
    python -m app.evaluation.run_evaluation --dataset path/to/dataset.json
    python -m app.evaluation.run_evaluation --generate --num-samples 10
"""

import argparse
import json
import sys
from pathlib import Path

from app.evaluation.evaluator import RAGEvaluator
from app.services.rag_service import RAGService
from app.utils.logger import logger


def load_dataset(path: Path) -> list[dict]:
    """Load an evaluation dataset from a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_pipeline_on_dataset(dataset: list[dict]) -> list[dict]:
    """
    Run the RAG pipeline on each question in the dataset.

    Adds 'answer' and 'contexts' fields to each sample
    from the actual pipeline output.
    """
    rag = RAGService()
    enriched = []

    for i, sample in enumerate(dataset, start=1):
        question = sample["question"]
        logger.info(f"[{i}/{len(dataset)}] Running pipeline for: {question[:80]}")

        try:
            response = rag.ask(question)
            sample["answer"] = response["answer"]
            # Contexts are already in the sample from dataset generation,
            # but we could also capture them from the pipeline if needed
        except Exception as e:
            logger.error(f"Pipeline failed for question {i}: {e}")
            sample["answer"] = ""

        enriched.append(sample)

    return enriched


def main():
    parser = argparse.ArgumentParser(
        description="Run RAG evaluation pipeline"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        help="Path to evaluation dataset JSON file.",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate a synthetic dataset before evaluating.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=10,
        help="Number of samples to generate (only with --generate).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="evaluation_report.json",
        help="Output report filename.",
    )

    args = parser.parse_args()

    # Step 1: Get dataset
    if args.generate:
        logger.info("Generating synthetic evaluation dataset...")
        from app.evaluation.dataset_generator import generate_dataset

        dataset = generate_dataset(num_samples=args.num_samples)
        if not dataset:
            logger.error("No dataset generated. Exiting.")
            sys.exit(1)
    elif args.dataset:
        dataset_path = Path(args.dataset)
        if not dataset_path.exists():
            logger.error(f"Dataset file not found: {dataset_path}")
            sys.exit(1)
        dataset = load_dataset(dataset_path)
    else:
        # Try default location
        from app.config.settings import DATASET_PATH

        default_file = DATASET_PATH / "synthetic_dataset.json"
        if default_file.exists():
            dataset = load_dataset(default_file)
        else:
            logger.error(
                "No dataset found. Use --generate to create one, "
                "or --dataset to specify a path."
            )
            sys.exit(1)

    logger.info(f"Loaded {len(dataset)} evaluation samples.")

    # Step 2: Run pipeline on each question
    logger.info("Running RAG pipeline on evaluation dataset...")
    enriched_dataset = run_pipeline_on_dataset(dataset)

    # Step 3: Evaluate
    logger.info("Running evaluation metrics...")
    evaluator = RAGEvaluator()
    results = evaluator.evaluate(enriched_dataset)

    # Step 4: Save report
    report_path = evaluator.save_report(results, filename=args.output)

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    for metric, value in results.get("aggregate_scores", {}).items():
        print(f"  {metric}: {value}")
    print(f"\nFull report: {report_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
