"""Tests for BM25 ranking."""

import pytest

from src.bm25 import BM25


@pytest.mark.parametrize("documents", [[], [[], []]])
def test_search_without_tokens(documents: list[list[str]]) -> None:
    """An index without tokens has no matches for a nonempty query."""
    assert BM25(documents).search(["server"], k=5) == []
