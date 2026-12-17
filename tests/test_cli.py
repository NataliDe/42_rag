"""Regression tests for argument parsing through the command line."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from src.indexer import build_and_save_index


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


def test_search_dataset_writes_ranked_results(tmp_path: Path) -> None:
    """Keep the input filename and question IDs when searching a dataset."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    source = corpus / "guide.txt"
    source.write_text("Configure the server", encoding="utf-8")
    index_path = tmp_path / "index.json"
    build_and_save_index(corpus, index_path, max_chunk_size=2000)
    dataset = tmp_path / "questions.json"
    dataset.write_text(json.dumps({"rag_questions": [
        {"question_id": "q1", "question": "server"},
        {"question_id": "q2", "question": "unmatched"},
    ]}), encoding="utf-8")
    output_dir = tmp_path / "results"

    result = run_cli(
        "search_dataset", "--dataset_path", str(dataset),
        "--save_directory", str(output_dir), "--index_path", str(index_path),
        "--k", "1",
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads((output_dir / dataset.name).read_text("utf-8"))
    first, second = payload["search_results"]
    assert payload["k"] == 1
    assert first["question_id"] == "q1"
    assert first["retrieved_sources"][0]["file_path"] == source.as_posix()
    assert second["question_id"] == "q2"
    assert second["retrieved_sources"] == []


def test_search_dataset_protects_input_file(tmp_path: Path) -> None:
    """Reject an output path that resolves to the input JSON."""
    dataset = tmp_path / "questions.json"
    original = '{"rag_questions": []}'
    dataset.write_text(original, encoding="utf-8")

    result = run_cli(
        "search_dataset", "--dataset_path", str(dataset),
        "--save_directory", str(tmp_path),
    )

    assert result.returncode != 0
    assert result.stderr.strip() == (
        "Error: Output path would overwrite the input dataset"
    )
    assert dataset.read_text(encoding="utf-8") == original


def test_evaluate_counts_one_of_two_reference_sources(tmp_path: Path) -> None:
    """Use the required flags and score one of two matches as 50 percent."""
    question = {"question_id": "q1", "question": "How does it work?"}
    matched = {
        "file_path": "guide.md",
        "first_character_index": 0,
        "last_character_index": 100,
    }
    missed = dict(matched, first_character_index=200, last_character_index=300)
    dataset = tmp_path / "reference.json"
    results = tmp_path / "results.json"
    dataset.write_text(json.dumps({"rag_questions": [
        dict(question, answer="Example answer", sources=[matched, missed]),
    ]}), encoding="utf-8")
    results.write_text(json.dumps({"k": 10, "search_results": [
        dict(question, retrieved_sources=[matched, matched]),
    ]}), encoding="utf-8")

    result = run_cli(
        "evaluate", "--student_search_results_path", str(results),
        "--dataset_path", str(dataset),
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        f"recall@{k}: 50.0%" for k in (1, 3, 5, 10)
    ]
