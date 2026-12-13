"""Retrieve relevant source locations from a persisted lexical index."""

from src.bm25 import BM25
from src.models import CorpusIndex, MinimalSource
from src.tokenizer import tokenize


class Retriever:
    """Search one corpus index with an in-memory BM25 ranking model."""

    def __init__(self, index: CorpusIndex) -> None:
        """Create a retriever for an already loaded corpus index.

        Args:
            index: Persisted chunks and their precomputed tokens.
        """
        self.index = index
        self.ranker = BM25([chunk.tokens for chunk in index.chunks])

    def search(self, query: str, k: int) -> list[MinimalSource]:
        """Return up to k source locations relevant to query.

        Args:
            query: Natural-language or identifier-based search query.
            k: Maximum number of results to return.

        Returns:
            Ranked source locations without the stored chunk text.

        Raises:
            ValueError: If k is not positive.
        """
        if k < 1:
            raise ValueError("k must be a positive integer")
        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        matches = self.ranker.search(query_tokens, k)
        return [
            MinimalSource(
                file_path=self.index.chunks[document_id].file_path,
                first_character_index=(
                    self.index.chunks[document_id].first_character_index
                ),
                last_character_index=(
                    self.index.chunks[document_id].last_character_index
                ),
            )
            for document_id, _score in matches
        ]
