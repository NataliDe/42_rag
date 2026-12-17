"""Run RAG pipeline operations on datasets of questions."""

from pathlib import Path

from tqdm import tqdm

from src.context import build_context_fragments
from src.generation import NO_INFORMATION, QwenGenerator
from src.indexer import load_index
from src.models import (
    MinimalAnswer,
    MinimalSearchResults,
    MinimalSource,
    RagDataset,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.retriever import Retriever


def answer_dataset(
    student_search_results_path: Path,
    save_directory: Path,
) -> Path:
    """Generate answers from the sources saved by search_dataset.

    Args:
        student_search_results_path: Input JSON with ranked sources.
        save_directory: Directory for generated answers.

    Returns:
        Path to the generated JSON file.

    Raises:
        ValueError: If the input is invalid or the output would overwrite it.
        OSError: If an input or output file cannot be accessed.
    """
    search_results = StudentSearchResults.model_validate_json(
        student_search_results_path.read_text(encoding="utf-8")
    )
    if search_results.k < 1:
        raise ValueError("k in the search results must be a positive integer")

    output_path = save_directory / student_search_results_path.name
    if output_path.resolve() == student_search_results_path.resolve() or (
        output_path.exists()
        and output_path.samefile(student_search_results_path)
    ):
        raise ValueError(
            "Output path would overwrite the input search results"
        )

    results: list[MinimalAnswer] = []
    generator: QwenGenerator | None = None

    for result in tqdm(
        search_results.search_results,
        desc="Generating answers",
        unit="question",
    ):
        context = build_context_fragments(result.retrieved_sources)
        generated_answer = NO_INFORMATION
        if context:
            if generator is None:
                generator = QwenGenerator()
            generated_answer = generator.generate(
                question=result.question,
                context=context,
            )

        results.append(
            MinimalAnswer(
                question_id=result.question_id,
                question=result.question,
                retrieved_sources=result.retrieved_sources,
                answer=generated_answer,
            )
        )

    output = StudentSearchResultsAndAnswer(
        search_results=results,
        k=search_results.k,
    )
    save_directory.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        output.model_dump_json(indent=2),
        encoding="utf-8",
    )

    return output_path


def answer(
    question: str,
    index_path: Path,
    k: int = 5,
) -> dict:
    """Generate an answer using retrieved source fragments.

    Args:
        question: Question to answer.
        index_path: Path to the saved corpus index.
        k: Maximum number of retrieved sources.

    Returns:
        Dictionary containing the question, sources and answer.
    """

    if not question.strip():
        raise ValueError("Question must not be empty")

    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")

    # 1. Load index
    index = load_index(index_path)

    # 2. Create retriever
    retriever = Retriever(index)

    # 3. Retrieve sources
    sources: list[MinimalSource] = retriever.search(
        question,
        k,
    )

    # 4. Build context
    context = build_context_fragments(sources)

    # 5. Generate answer
    if not context:
        generated_answer = NO_INFORMATION
    else:
        generator = QwenGenerator()

        generated_answer = generator.generate(
            question=question,
            context=context,
        )

    # 6. Return answer and sources
    return {
        "question": question,
        "retrieved_sources": [
            source.model_dump()
            for source in sources
        ],
        "answer": generated_answer,
    }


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
