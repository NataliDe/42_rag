from pathlib import Path

import pytest

from src.context import build_context, read_source
from src.models import MinimalSource


def test_read_source(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    path.write_text("Hello Python World", encoding="utf-8")

    source = MinimalSource(
        file_path=str(path),
        first_character_index=6,
        last_character_index=12,
    )

    assert read_source(source) == "Python"


def test_invalid_coordinates(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    path.write_text("Hello", encoding="utf-8")

    source = MinimalSource(
        file_path=str(path),
        first_character_index=10,
        last_character_index=20,
    )

    with pytest.raises(ValueError):
        read_source(source)


def test_build_context(tmp_path: Path) -> None:
    path = tmp_path / "example.py"
    path.write_text("Hello Python World", encoding="utf-8")

    sources = [
        MinimalSource(
            file_path=str(path),
            first_character_index=0,
            last_character_index=5,
        ),
        MinimalSource(
            file_path=str(path),
            first_character_index=6,
            last_character_index=12,
        ),
    ]

    context = build_context(sources)

    assert "Hello" in context
    assert "Python" in context
    assert str(path) in context


def test_empty_sources() -> None:
    assert build_context([]) == ""


def test_build_context_skips_bad_sources(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Keep valid context when a source is missing or its range is invalid."""
    path = tmp_path / "example.py"
    path.write_text("Hello Python World", encoding="utf-8")
    valid = MinimalSource(
        file_path=str(path),
        first_character_index=6,
        last_character_index=12,
    )
    missing = valid.model_copy(
        update={"file_path": str(tmp_path / "missing.py")}
    )
    invalid_range = valid.model_copy(update={"last_character_index": 100})

    context = build_context([missing, valid, invalid_range])

    assert context == f"File: {path}\nCharacters: 6-12\nContent:\nPython"
    assert "Skipping source" in caplog.text
    assert "missing.py" in caplog.text
    assert "Invalid source range" in caplog.text
