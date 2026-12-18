"""Split corpus files into chunks of at most max_chunk_size characters."""

import ast
import re
import warnings

from src.models import Chunk

HEADING_RE = re.compile(r"#{1,6}\s")
FENCES = ("```", "~~~")
MIN_SECTION_SIZE = 200
MARKDOWN_CHUNK_TARGET = 1500
PYTHON_CHUNK_TARGET = 2000
TEXT_CHUNK_TARGET = 2000
SEPARATORS = ("\n\n", "\n")
DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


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


def find_markdown_headings(text: str) -> list[tuple[int, str]]:
    """Return the offsets and titles of headings used for Markdown sections."""
    headings: list[tuple[int, str]] = []
    for start, end in find_markdown_sections(text):
        if HEADING_RE.match(text, start, end):
            line = text[start:end].splitlines()[0]
            headings.append((start, line.lstrip("#").strip()))
    return headings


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


def make_chunks(
    file_path: str,
    text: str,
    sections: list[tuple[int, int]],
    max_chunk_size: int,
) -> list[Chunk]:
    """Merge short sections, split long ones and build non-empty chunks.

    Args:
        file_path: Path stored in each chunk (as in the corpus).
        text: File content.
        sections: Consecutive (start, end) spans covering the text.
        max_chunk_size: Maximum chunk length in characters.

    Returns:
        List of non-empty chunks.
    """
    chunks: list[Chunk] = []
    for section_start, section_end in merge_short_sections(
        sections, MIN_SECTION_SIZE
    ):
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
    return make_chunks(
        file_path, text, find_markdown_sections(text), max_chunk_size
    )


def line_offsets(text: str) -> list[int]:
    """Return the character offset where each line starts.

    Args:
        text: File content.

    Returns:
        List where index i is the offset of line i + 1.
    """
    return [0] + [match.end() for match in re.finditer("\n", text)]


def node_start(node: ast.stmt, offsets: list[int]) -> int:
    """Return the offset of the line where a statement begins.

    Decorators count as part of the decorated function or class.

    Args:
        node: Statement node from the AST.
        offsets: Line start offsets from line_offsets().

    Returns:
        Character offset of the statement's first line.
    """
    first_line = node.lineno
    if isinstance(node, DEFINITIONS) and node.decorator_list:
        first_line = node.decorator_list[0].lineno
    return offsets[first_line - 1]


def find_python_sections(
    body: list[ast.stmt],
    start: int,
    end: int,
    offsets: list[int],
    max_size: int,
) -> list[tuple[int, int]]:
    """Split a span at the statements of body.

    Classes and functions longer than max_size are split
    recursively at the statements of their own body.

    Args:
        body: Statements contained in the span.
        start: Span start (inclusive).
        end: Span end (exclusive).
        offsets: Line start offsets from line_offsets().
        max_size: Maximum section length before recursing.

    Returns:
        List of (start, end) spans covering [start, end).
    """
    starts = [start] + [node_start(node, offsets) for node in body[1:]]
    ends = starts[1:] + [end]
    sections: list[tuple[int, int]] = []
    for node, section_start, section_end in zip(body, starts, ends):
        too_long = section_end - section_start > max_size
        if too_long and isinstance(node, DEFINITIONS) and len(node.body) > 1:
            sections.extend(
                find_python_sections(
                    node.body, section_start, section_end, offsets, max_size
                )
            )
        else:
            sections.append((section_start, section_end))
    return sections


def chunk_python(
    file_path: str, text: str, max_chunk_size: int
) -> list[Chunk]:
    """Chunk a Python file along its classes, functions and statements.

    Falls back to plain line-based splitting if the file cannot be parsed.

    Args:
        file_path: Path stored in each chunk (as in the corpus).
        text: File content.
        max_chunk_size: Maximum chunk length in characters.

    Returns:
        List of non-empty chunks.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tree: ast.Module | None = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        tree = None
    if tree is None or not tree.body:
        sections = [(0, len(text))]
    else:
        sections = find_python_sections(
            tree.body, 0, len(text), line_offsets(text), max_chunk_size
        )
    return make_chunks(file_path, text, sections, max_chunk_size)


def chunk_file(
    file_path: str, text: str, max_chunk_size: int
) -> list[Chunk]:
    """Chunk a file with the strategy matching its extension.

    Each format has a target within the caller's maximum chunk size.

    Args:
        file_path: Path stored in each chunk (as in the corpus).
        text: File content.
        max_chunk_size: Maximum chunk length in characters.

    Returns:
        List of non-empty chunks.
    """
    if file_path.endswith(".py"):
        return chunk_python(
            file_path, text, min(max_chunk_size, PYTHON_CHUNK_TARGET)
        )
    target = (
        MARKDOWN_CHUNK_TARGET if file_path.lower().endswith(".md")
        else TEXT_CHUNK_TARGET
    )
    return chunk_markdown(file_path, text, min(max_chunk_size, target))
