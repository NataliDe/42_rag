"""Okapi BM25 ranking over tokenized documents."""

import heapq
import math
from collections import Counter

K1 = 1.5
B = 0.45


def inverse_document_frequency(df: int, size: int) -> float:
    """Return the BM25 IDF of a term found in df of size documents.

    Args:
        df: Number of documents containing the term.
        size: Total number of documents.

    Returns:
        Positive weight, higher for rarer terms.
    """
    return math.log(1 + (size - df + 0.5) / (df + 0.5))


class BM25:
    """Inverted index with precomputed BM25 term weights."""

    def __init__(
        self, documents: list[list[str]], k1: float = K1, b: float = B
    ) -> None:
        """Build the index.

        Args:
            documents: One list of tokens per document.
            k1: Term frequency saturation.
            b: Strength of document length normalization.
        """
        self.postings: dict[str, list[tuple[int, float]]] = {}
        size = len(documents)
        lengths = [len(tokens) for tokens in documents]
        total_length = sum(lengths)
        if total_length == 0:
            return

        average = total_length / size
        term_counts = [Counter(tokens) for tokens in documents]
        document_frequency: Counter[str] = Counter()
        for counts in term_counts:
            document_frequency.update(counts.keys())
        for doc_id, counts in enumerate(term_counts):
            norm = k1 * (1 - b + b * lengths[doc_id] / average)
            for term, tf in counts.items():
                idf = inverse_document_frequency(
                    document_frequency[term], size
                )
                weight = idf * tf * (k1 + 1) / (tf + norm)
                self.postings.setdefault(term, []).append((doc_id, weight))

    def search(self, query: list[str], k: int) -> list[tuple[int, float]]:
        """Return the k best documents for a tokenized query.

        Args:
            query: Query tokens.
            k: Number of results.

        Returns:
            (document id, score) pairs, best first.
        """
        scores: dict[int, float] = {}
        for term in set(query):
            for doc_id, weight in self.postings.get(term, []):
                scores[doc_id] = scores.get(doc_id, 0.0) + weight
        return heapq.nlargest(k, scores.items(), key=lambda item: item[1])
