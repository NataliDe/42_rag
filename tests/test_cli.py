"""Regression tests for argument parsing through the command line."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


def run_cli(*arguments: str) -> subprocess.CompletedProcess[str]:
    """Run the RAG CLI and capture its output and exit status."""
    return subprocess.run(
        [sys.executable, "-m", "src", *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("value", ["abc", "1.5", "True", "0", "2001"])
def test_index_rejects_invalid_chunk_size(value: str, tmp_path: Path) -> None:
    """Reject invalid limits before replacing an existing index."""
    output = tmp_path / "index.json"
    output.write_text("existing index", encoding="utf-8")
    result = run_cli(
        "index", f"--max_chunk_size={value}", "--output_path", str(output)
    )

    assert result.returncode != 0
    assert result.stderr.strip() == (
        "Error: max_chunk_size must be an integer from 1 to 2000"
    )
    assert output.read_text(encoding="utf-8") == "existing index"


@pytest.mark.parametrize("value", ["abc", "1.5", "True", "0", "-1"])
def test_search_rejects_invalid_k(value: str, tmp_path: Path) -> None:
    """Reject invalid result counts before opening the index."""
    result = run_cli(
        "search", "server", f"--k={value}",
        "--index_path", str(tmp_path / "missing.json"),
    )

    assert result.returncode != 0
    assert result.stderr.strip() == "Error: k must be a positive integer"


def test_search_treats_numeric_query_as_text(tmp_path: Path) -> None:
    """Index a corpus and search for a numeric token through Fire."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "codes.txt"
    source.write_text("Status code 123", encoding="utf-8")
    index_path = tmp_path / "index.json"
    indexed = run_cli(
        "index", "--corpus_path", str(corpus),
        "--output_path", str(index_path), "--max_chunk_size", "2000",
    )
    assert indexed.returncode == 0, indexed.stderr

    result = run_cli(
        "search", "123", "--k", "1", "--index_path", str(index_path)
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["query"] == "123"
    assert payload["retrieved_sources"][0]["file_path"] == source.as_posix()
