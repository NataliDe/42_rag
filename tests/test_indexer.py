"""Tests for corpus indexing and JSON persistence."""

from pathlib import Path

from src.indexer import build_and_save_index, load_index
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
