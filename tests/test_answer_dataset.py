"""Tests for generating answers from saved search results."""

from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from src.__main__ import main
from src.generation import NO_INFORMATION
from src.models import (
    MinimalSearchResults,
    MinimalSource,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from src.pipeline import answer_dataset


def test_answer_dataset_reuses_sources_and_generator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use saved sources and initialize the generator once through the CLI."""
    corpus_file = tmp_path / "guide.txt"
    corpus_file.write_text("Source text", encoding="utf-8")
    source = MinimalSource(
        file_path=str(corpus_file),
        first_character_index=0,
        last_character_index=11,
    )
    results = StudentSearchResults(
        search_results=[
            MinimalSearchResults(
                question_id="q1", question="First?", retrieved_sources=[source]
            ),
            MinimalSearchResults(
                question_id="q2", question="Unknown?", retrieved_sources=[]
            ),
            MinimalSearchResults(
                question_id="q3", question="Last?", retrieved_sources=[source]
            ),
        ],
        k=10,
    )
    input_path = tmp_path / "results.json"
    input_path.write_text(results.model_dump_json(), encoding="utf-8")
    output_dir = tmp_path / "answers"
    monkeypatch.setattr(sys, "argv", [
        "src", "answer_dataset",
        "--student_search_results_path", str(input_path),
        "--save_directory", str(output_dir),
    ])

    with patch("src.pipeline.QwenGenerator", autospec=True) as generator:
        generate = generator.return_value.generate
        generate.side_effect = ["First answer", "Last answer"]
        main()

    generator.assert_called_once_with()
    assert [call.kwargs["question"] for call in generate.call_args_list] == [
        "First?", "Last?"
    ]
    assert all(
        any("Source text" in fragment for fragment in call.kwargs["context"])
        for call in generate.call_args_list
    )
    output = StudentSearchResultsAndAnswer.model_validate_json(
        (output_dir / input_path.name).read_text(encoding="utf-8")
    )
    assert output.k == results.k
    preserved = [
        row.model_dump(exclude={"answer"}) for row in output.search_results
    ]
    assert preserved == [row.model_dump() for row in results.search_results]
    assert [row.answer for row in output.search_results] == [
        "First answer", NO_INFORMATION, "Last answer"
    ]


def test_answer_dataset_protects_input_file(tmp_path: Path) -> None:
    """Reject an output location that points at the search results."""
    input_path = tmp_path / "results.json"
    original = StudentSearchResults(search_results=[], k=10).model_dump_json()
    input_path.write_text(original, encoding="utf-8")

    with pytest.raises(ValueError, match="overwrite the input search results"):
        answer_dataset(input_path, tmp_path)

    assert input_path.read_text(encoding="utf-8") == original
