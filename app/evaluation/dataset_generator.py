"""
Synthetic evaluation dataset generator.

Uses the RAG pipeline's own LLM to generate question/answer pairs
from indexed document chunks, creating a synthetic evaluation dataset.

Usage:
    python -m app.evaluation.dataset_generator --num-samples 10
"""

import json
import random
from pathlib import Path

from app.config.settings import DATASET_PATH
from app.vectorstore.vectorstore_factory import VectorStoreFactory
from app.llm.llm_factory import LLMFactory
from app.utils.logger import logger

GENERATION_PROMPT = """You are creating a question-answer dataset for evaluating a document Q&A system.

Given the following text chunk from a document, generate exactly ONE question and its correct answer based ONLY on the information in the chunk.

Text Chunk:
{chunk_text}

Respond in EXACTLY this JSON format (no extra text):
{{"question": "your question here", "answer": "the correct answer based on the chunk"}}
"""


def generate_dataset(
    num_samples: int = 10,
    output_path: Path | None = None,
) -> list[dict]:
    """
    Generate a synthetic evaluation dataset from indexed documents.

    Args:
        num_samples: Number of Q&A pairs to generate.
        output_path: Where to save the dataset JSON. Defaults to DATASET_PATH.

    Returns:
        List of evaluation samples.
    """
    if output_path is None:
        output_path = DATASET_PATH
    output_path.mkdir(parents=True, exist_ok=True)

    vectorstore = VectorStoreFactory.get_vectorstore()
    all_docs = vectorstore.get_all_documents()

    if not all_docs:
        logger.warning("No indexed documents found. Cannot generate dataset.")
        return []

    # Sample chunks
    if len(all_docs) > num_samples:
        selected = random.sample(all_docs, num_samples)
    else:
        selected = all_docs
        logger.warning(
            f"Only {len(all_docs)} chunks available, generating {len(all_docs)} samples."
        )

    llm = LLMFactory.get_llm()
    dataset = []

    for i, doc in enumerate(selected, start=1):
        logger.info(f"Generating sample {i}/{len(selected)}...")

        prompt = GENERATION_PROMPT.format(chunk_text=doc.page_content[:1500])

        try:
            response = llm.generate(prompt)

            # Parse JSON from response
            # Handle potential markdown code blocks
            text = response.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[-1]
                text = text.rsplit("```", 1)[0]

            qa_pair = json.loads(text.strip())

            dataset.append({
                "question": qa_pair["question"],
                "ground_truth": qa_pair["answer"],
                "contexts": [doc.page_content],
                "source": doc.metadata.get("source", "unknown"),
                "page": doc.metadata.get("page", 0),
            })

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"Failed to parse LLM response for sample {i}: {e}")
            continue

    # Save dataset
    dataset_file = output_path / "synthetic_dataset.json"
    with open(dataset_file, "w", encoding="utf-8") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    logger.info(f"Generated {len(dataset)} samples → {dataset_file}")
    return dataset


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate synthetic eval dataset")
    parser.add_argument("--num-samples", type=int, default=10)
    args = parser.parse_args()

    generate_dataset(num_samples=args.num_samples)
