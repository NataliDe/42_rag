"""Discover and read corpus files for indexing."""

from pathlib import Path

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".py", ".md", ".txt"})


def find_files(root: Path) -> list[Path]:
    """Return all supported files under root, sorted by path.

    Args:
        root: Directory to search recursively.

    Returns:
        Sorted list of file paths with a supported extension.
    """
    if not root.is_dir():
        raise ValueError(f"Invalid directory: {root}")
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def read_file(path: Path) -> str | None:
    """Read a text file exactly as stored on disk.

    Args:
        path: File to read.

    Returns:
        File content, or None if the file cannot be read or decoded.
    """
    try:
        with open(path, encoding="utf-8", newline="") as file:
            return file.read()
    except (OSError, UnicodeDecodeError) as error:
        print(f"Warning: Cannot read {path}: {error}")
        return None
