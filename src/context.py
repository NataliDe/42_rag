"""Read retrieved source fragments and prepare context for the LLM."""

import logging
from pathlib import Path

from src.models import MinimalSource

CONTEXT_SEPARATOR = "\n\n---\n\n"

logger = logging.getLogger(__name__)


def read_source(source: MinimalSource) -> str:
    """Read a source fragment using its character coordinates.

    Args:
        source: Source location containing a file path and character range.

    Returns:
        Text extracted from the source file.

    Raises:
        ValueError: If source coordinates or UTF-8 encoding are invalid.
        OSError: If the source file cannot be read.
    """
    path = Path(source.file_path)

    with open(path, encoding="utf-8", newline="") as file:
        text = file.read()

    start = source.first_character_index
    end = source.last_character_index

    if not 0 <= start < end <= len(text):
        raise ValueError(f"Invalid source range: {path}")

    return text[start:end]


def build_context(sources: list[MinimalSource]) -> str:
    """Join readable source fragments into one text context."""
    return CONTEXT_SEPARATOR.join(build_context_fragments(sources))


def build_context_fragments(sources: list[MinimalSource]) -> list[str]:
    """Format readable source fragments in retrieval order.

    Unreadable sources and invalid ranges are skipped with a warning.

    Args:
        sources: Retrieved source locations.

    Returns:
        Separate source fragments with file paths and character ranges.
    """
    fragments: list[str] = []

    for source in sources:
        try:
            text = read_source(source)
        except (OSError, ValueError) as error:
            logger.warning("Skipping source %s: %s", source.file_path, error)
            continue

        fragment = (
            f"File: {source.file_path}\n"
            f"Characters: {source.first_character_index}-"
            f"{source.last_character_index}\n"
            f"Content:\n{text}"
        )

        fragments.append(fragment)

    return fragments
