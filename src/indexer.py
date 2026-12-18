"""Build and persist the lexical index used by the RAG pipeline."""

from bisect import bisect_right
from pathlib import Path

from tqdm import tqdm

from src.chunking import chunk_file, find_markdown_headings
from src.loader import find_files, read_file
from src.models import CorpusIndex, IndexedChunk
from src.tokenizer import tokenize

MAX_CHUNK_SIZE = 2000


def build_index(
    corpus_path: Path, max_chunk_size: int
) -> CorpusIndex:
    """Read a corpus, split its files and tokenize every resulting chunk.

    Args:
        corpus_path: Directory containing the source corpus.
        max_chunk_size: Maximum number of characters in one chunk.

    Returns:
        A complete in-memory index ready to be saved or searched.

    Raises:
        ValueError: If corpus_path is not a directory or max_chunk_size
            is invalid.
    """
    if type(max_chunk_size) is not int or not (
        1 <= max_chunk_size <= MAX_CHUNK_SIZE
    ):
        raise ValueError(
            f"max_chunk_size must be an integer from 1 to {MAX_CHUNK_SIZE}"
        )

    indexed_chunks: list[IndexedChunk] = []
    paths = find_files(corpus_path)
    for path in tqdm(paths, desc="Indexing", unit="file"):
        text = read_file(path)
        if text is None:
            continue
        headings = (
            find_markdown_headings(text)
            if path.suffix.lower() == ".md" else []
        )
        for chunk in chunk_file(path.as_posix(), text, max_chunk_size):
            start = chunk.first_character_index
            tokens = tokenize(chunk.text)
            heading_index = bisect_right(
                headings, start, key=lambda heading: heading[0]
            ) - 1
            if heading_index >= 0:
                heading_start, title = headings[heading_index]
                if heading_start < start:
                    tokens.extend(tokenize(title))
            indexed_chunks.append(
                IndexedChunk(
                    **chunk.model_dump(),
                    tokens=tokens,
                )
            )
    return CorpusIndex(
        max_chunk_size=max_chunk_size,
        chunks=indexed_chunks,
    )


def save_index(index: CorpusIndex, output_path: Path) -> None:
    """Save an index as UTF-8 JSON, creating its parent directory if needed.

    Args:
        index: Index to persist.
        output_path: Destination JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        index.model_dump_json(indent=2),
        encoding="utf-8",
    )


def load_index(index_path: Path) -> CorpusIndex:
    """Load a previously saved corpus index from JSON.

    Args:
        index_path: JSON file created by save_index().

    Returns:
        The validated corpus index.

    Raises:
        ValueError: If index_path is not a regular file.
        OSError: If the index cannot be read.
    """
    if not index_path.is_file():
        raise ValueError(
            f"Index not found at {index_path}. Run the index command first."
        )
    return CorpusIndex.model_validate_json(
        index_path.read_text(encoding="utf-8")
    )


def build_and_save_index(
    corpus_path: Path, output_path: Path, max_chunk_size: int
) -> CorpusIndex:
    """Build a corpus index and persist it to disk.

    Args:
        corpus_path: Directory containing the source corpus.
        output_path: Destination JSON file.
        max_chunk_size: Maximum number of characters in one chunk.

    Returns:
        The index that was written to output_path.
    """
    index = build_index(corpus_path, max_chunk_size)
    save_index(index, output_path)
    return index
