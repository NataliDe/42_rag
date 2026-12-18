"""Tests for corpus indexing and JSON persistence."""

from pathlib import Path

import pytest

from src import chunking
from src.indexer import build_and_save_index, build_index, load_index
from src.retriever import Retriever


def test_indexer_persists_chunk_text_and_tokens(tmp_path: Path) -> None:
    """The saved index retains source ranges and retrieval tokens."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    python_file = corpus / "example.py"
    python_file.write_text(
        "def configure_server():\n"
        "    return 'OpenAI server configuration'\n",
        encoding="utf-8",
    )
    markdown_file = corpus / "guide.md"
    markdown_file.write_text(
        "# Configuration\n\nConfigure the OpenAI compatible server.\n",
        encoding="utf-8",
    )
    output_path = tmp_path / "processed" / "index.json"

    index = build_and_save_index(corpus, output_path, max_chunk_size=80)
    saved_index = load_index(output_path)

    assert len(index.chunks) == 2
    assert saved_index == index
    assert all(len(chunk.text) <= 80 for chunk in saved_index.chunks)
    assert any("configure" in chunk.tokens for chunk in saved_index.chunks)
    assert all(
        chunk.first_character_index == 0 for chunk in saved_index.chunks
    )


def test_retriever_returns_ranked_source_locations(tmp_path: Path) -> None:
    """Identifier tokens retrieve the source chunk in which they occur."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    expected_file = corpus / "server.py"
    expected_file.write_text(
        "def configure_openai_server():\n"
        "    return 'configured'\n",
        encoding="utf-8",
    )
    (corpus / "cache.py").write_text(
        "def clear_cache():\n"
        "    return None\n",
        encoding="utf-8",
    )

    index = build_and_save_index(
        corpus,
        tmp_path / "processed" / "index.json",
        max_chunk_size=2000,
    )
    sources = Retriever(index).search("configure OpenAI server", k=1)

    assert len(sources) == 1
    assert sources[0].file_path == expected_file.as_posix()
    assert sources[0].first_character_index == 0


def test_markdown_continuations_inherit_heading_tokens(tmp_path: Path) -> None:
    """Index the closest heading without changing source text or offsets."""
    source = tmp_path / "guide.md"
    first_section = "# Cache settings\n\n" + "Set the memory limit.\n" * 15
    second_section = "\n## Storage options\n\n" + "Set the disk limit.\n" * 15
    text = first_section + second_section
    source.write_text(text, encoding="utf-8")

    index = build_index(tmp_path, max_chunk_size=80)
    first, continuation = index.chunks[:2]
    assert first.tokens.count("cache") == 1
    assert "cache" not in continuation.text.lower()
    assert "cache" in continuation.tokens
    last = index.chunks[-1]
    assert "storage" not in last.text.lower()
    assert "storage" in last.tokens
    assert "cache" not in last.tokens
    for chunk in index.chunks:
        start = chunk.first_character_index
        end = chunk.last_character_index
        assert chunk.file_path == source.as_posix()
        assert chunk.text == text[start:end]


def test_indexer_applies_markdown_size_target(tmp_path: Path) -> None:
    """Use shorter Markdown chunks and respect a smaller caller limit."""
    text = "x" * 4000
    markdown = tmp_path / "guide.md"
    python = tmp_path / "example.py"
    for path in (markdown, python):
        path.write_text(text, encoding="utf-8")

    index = build_index(tmp_path, max_chunk_size=2000)
    markdown_sizes = [
        len(chunk.text) for chunk in index.chunks
        if chunk.file_path == markdown.as_posix()
    ]
    python_sizes = [
        len(chunk.text) for chunk in index.chunks
        if chunk.file_path == python.as_posix()
    ]
    assert max(markdown_sizes) == 1500
    assert max(python_sizes) == 2000

    limited = build_index(tmp_path, max_chunk_size=800)
    assert max(len(chunk.text) for chunk in limited.chunks) == 800
    for chunk in index.chunks + limited.chunks:
        assert chunk.text == text[
            chunk.first_character_index:chunk.last_character_index
        ]


def test_python_and_text_targets_can_be_set_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Apply each format's target within the requested maximum."""
    monkeypatch.setattr(chunking, "PYTHON_CHUNK_TARGET", 1200)
    monkeypatch.setattr(chunking, "TEXT_CHUNK_TARGET", 900)
    text = "x" * 4000

    for path, target in (("example.py", 1200), ("example.txt", 900)):
        chunks = chunking.chunk_file(path, text, max_chunk_size=2000)
        assert max(len(chunk.text) for chunk in chunks) == target
        limited = chunking.chunk_file(path, text, max_chunk_size=600)
        assert max(len(chunk.text) for chunk in limited) == 600
