"""Run RAG pipeline operations on datasets of questions."""

from pathlib import Path

from tqdm import tqdm

from src.indexer import load_index
from src.models import (
    MinimalSearchResults,
    RagDataset,
    StudentSearchResults,
)
from src.retriever import Retriever


def search_dataset(
    dataset_path: Path,
    index_path: Path,
    save_directory: Path,
    k: int = 5,
) -> Path:
    """Search the corpus for every question in a dataset.

    Args:
        dataset_path: Path to the input JSON dataset.
        index_path: Path to the saved corpus index.
        save_directory: Directory where results will be saved.
        k: Maximum number of sources per question.

    Returns:
        Path to the generated JSON file.

    Raises:
        ValueError: If k or the input JSON is invalid, or the output
            would overwrite the input dataset.
        OSError: If a file cannot be read or written.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")

    output_path = save_directory / dataset_path.name
    if output_path.resolve() == dataset_path.resolve():
        raise ValueError("Output path would overwrite the input dataset")

    dataset = RagDataset.model_validate_json(
        dataset_path.read_text(encoding="utf-8")
    )

    index = load_index(index_path)
    retriever = Retriever(index)

    results: list[MinimalSearchResults] = []

    for question in tqdm(
        dataset.rag_questions,
        desc="Searching",
        unit="question",
    ):
        sources = retriever.search(question.question, k)

        results.append(
            MinimalSearchResults(
                question_id=question.question_id,
                question=question.question,
                retrieved_sources=sources,
            )
        )

    output = StudentSearchResults(
        search_results=results,
        k=k,
    )

    save_directory.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        output.model_dump_json(indent=2),
        encoding="utf-8",
    )

    return output_path
