"""Split corpus files into chunks of at most max_chunk_size characters."""

import re

from src.models import Chunk

HEADING_RE = re.compile(r"#{1,6}\s")
FENCES = ("```", "~~~")
MIN_SECTION_SIZE = 200
SEPARATORS = ("\n\n", "\n")


def find_markdown_sections(text: str) -> list[tuple[int, int]]:
    """Split Markdown text into sections, each starting at a heading.

    Headings inside fenced code blocks are ignored.

    Args:
        text: Markdown content.

    Returns:
        List of (start, end) character spans covering the whole text.
    """
    starts = [0]
    in_fence = False
    position = 0
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith(FENCES):
            in_fence = not in_fence
        elif not in_fence and HEADING_RE.match(line) and position > 0:
            starts.append(position)
        position += len(line)
    ends = starts[1:] + [len(text)]
    return list(zip(starts, ends))


def merge_short_sections(
    sections: list[tuple[int, int]], min_size: int
) -> list[tuple[int, int]]:
    """Merge every section shorter than min_size into the following one.

    Args:
        sections: Consecutive (start, end) spans.
        min_size: Minimum section length in characters.

    Returns:
        List of merged (start, end) spans.
    """
    merged: list[tuple[int, int]] = []
    pending_start: int | None = None
    for start, end in sections:
        if pending_start is None:
            pending_start = start
        if end - pending_start >= min_size:
            merged.append((pending_start, end))
            pending_start = None
    if pending_start is not None:
        merged.append((pending_start, sections[-1][1]))
    return merged


def find_cut(text: str, start: int, max_size: int) -> int:
    """Find where to cut a span so the first piece fits in max_size.

    Prefers a blank line, then a line break, in the second half
    of the window. Falls back to a hard cut at max_size.

    Args:
        text: Full file content.
        start: Start of the span to cut.
        max_size: Maximum piece length.

    Returns:
        Index of the cut (end of the first piece).
    """
    limit = start + max_size
    for separator in SEPARATORS:
        index = text.rfind(separator, start + max_size // 2, limit)
        if index != -1:
            return index + len(separator)
    return limit


def split_span(
    text: str, start: int, end: int, max_size: int
) -> list[tuple[int, int]]:
    """Split a span into pieces of at most max_size characters.

    Args:
        text: Full file content.
        start: Span start (inclusive).
        end: Span end (exclusive).
        max_size: Maximum piece length.

    Returns:
        List of (start, end) pieces covering the span.

    Raises:
        ValueError: If max_size is smaller than 1.
    """
    if max_size < 1:
        raise ValueError("max_size must be a positive integer")
    pieces: list[tuple[int, int]] = []
    while end - start > max_size:
        cut = find_cut(text, start, max_size)
        pieces.append((start, cut))
        start = cut
    pieces.append((start, end))
    return pieces


def chunk_markdown(
    file_path: str, text: str, max_chunk_size: int
) -> list[Chunk]:
    """Chunk a Markdown or plain-text file by headings.

    Args:
        file_path: Path stored in each chunk (as in the corpus).
        text: File content.
        max_chunk_size: Maximum chunk length in characters.

    Returns:
        List of non-empty chunks.
    """
    sections = merge_short_sections(
        find_markdown_sections(text), MIN_SECTION_SIZE
    )
    chunks: list[Chunk] = []
    for section_start, section_end in sections:
        for start, end in split_span(
            text, section_start, section_end, max_chunk_size
        ):
            piece = text[start:end]
            if piece.strip():
                chunks.append(
                    Chunk(
                        file_path=file_path,
                        first_character_index=start,
                        last_character_index=end,
                        text=piece,
                    )
                )
    return chunks
