"""Tests for Markdown and Python chunking."""

from src.chunking import chunk_markdown, chunk_python


def test_chunk_size() -> None:
    text = "Hello world\n" * 5000

    chunks = chunk_markdown(
        file_path="test.md",
        text=text,
        max_chunk_size=2000,
    )

    for chunk in chunks:
        assert len(chunk.text) <= 2000


def test_empty_file() -> None:
    text = ""

    chunks = chunk_markdown(
        file_path="test.md",
        text=text,
        max_chunk_size=2000,
    )

    assert chunks == []


def test_no_missing_text() -> None:
    text = (
        "# Introduction\n"
        "Hello world!\n\n"
        "## Installation\n"
        "Run pip install.\n"
    )

    chunks = chunk_markdown(
        file_path="test.md",
        text=text,
        max_chunk_size=20,
    )

    reconstructed = "".join(chunk.text for chunk in chunks)

    assert reconstructed == text


def test_chunk_coordinates() -> None:
    text = (
        "# Introduction\n\n"
        "Hello world!\n\n"
        "## Installation\n\n"
        "Run pip install.\n"
    )

    chunks = chunk_markdown(
        file_path="test.md",
        text=text,
        max_chunk_size=20,
    )

    for chunk in chunks:
        start = chunk.first_character_index
        end = chunk.last_character_index

        assert start >= 0
        assert end <= len(text)
        assert start < end
        assert text[start:end] == chunk.text


def test_python_functions() -> None:
    text = (
        "def hello():\n"
        "    print('Hello')\n"
        "\n"
        "def goodbye():\n"
        "    print('Goodbye')\n"
    )

    chunks = chunk_python(
        file_path="test.py",
        text=text,
        max_chunk_size=50,
    )

    assert len(chunks) == 2

    assert "def hello" in chunks[0].text
    assert "def goodbye" in chunks[1].text


def test_python_decorators() -> None:
    text = (
        "def first():\n"
        "    return 1\n"
        "\n"
        "@staticmethod\n"
        "def second():\n"
        "    return 2\n"
    )

    chunks = chunk_python(
        file_path="test.py",
        text=text,
        max_chunk_size=50,
    )

    assert len(chunks) == 2
    assert "@staticmethod" in chunks[1].text
    assert "def second" in chunks[1].text


def test_python_syntax_error() -> None:
    text = (
        "def broken(\n"
        "    print('Hello')\n"
    )

    chunks = chunk_python(
        file_path="test.py",
        text=text,
        max_chunk_size=20,
    )

    assert len(chunks) > 0

    for chunk in chunks:
        assert len(chunk.text) <= 20
        assert (
            text[
                chunk.first_character_index:
                chunk.last_character_index
            ] == chunk.text
        )


def test_large_python_function() -> None:
    text = (
        "def process_data():\n"
        + "    print('Processing data')\n" * 100
    )

    chunks = chunk_python(
        file_path="test.py",
        text=text,
        max_chunk_size=200,
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk.text) <= 200
        assert (
            text[
                chunk.first_character_index:
                chunk.last_character_index
            ] == chunk.text
        )


def test_multiple_statements_same_line() -> None:
    text = "x = 1; y = 2; z = 3\n"

    chunks = chunk_python(
        file_path="test.py",
        text=text,
        max_chunk_size=10,
    )

    for chunk in chunks:
        assert 0 <= chunk.first_character_index
        assert chunk.last_character_index <= len(text)
        assert chunk.first_character_index < chunk.last_character_index
        assert len(chunk.text) <= 10
        assert (
            text[
                chunk.first_character_index:
                chunk.last_character_index
            ] == chunk.text
        )
