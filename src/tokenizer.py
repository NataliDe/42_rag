"""Turn text into lowercase search tokens for BM25."""

import re

WORD_RE = re.compile(r"[A-Za-z0-9_]+")
CAMEL_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "if", "in", "is", "it", "of", "on", "or",
    "that", "the", "this", "to", "what", "when", "where", "which", "with",
})


def split_identifier(word: str) -> list[str]:
    """Split a snake_case or camelCase identifier into its parts.

    Args:
        word: Identifier such as "trust_remote_code" or "LoRAConfig".

    Returns:
        Parts of the identifier, e.g. ["Lo", "RA", "Config"].
    """
    parts: list[str] = []
    for piece in word.split("_"):
        parts.extend(CAMEL_RE.findall(piece))
    return parts


def tokenize(text: str) -> list[str]:
    """Return search tokens: whole words plus identifier parts.

    Whole identifiers are kept so exact names still match;
    their parts are added so paraphrased questions match too.

    Args:
        text: Any text (question, code or documentation).

    Returns:
        Lowercase tokens without stopwords and one-letter tokens.
    """
    tokens: list[str] = []
    for word in WORD_RE.findall(text):
        candidates = [word]
        parts = split_identifier(word)
        if len(parts) > 1:
            candidates.extend(parts)
        for candidate in candidates:
            token = candidate.lower()
            if len(token) > 1 and token not in STOPWORDS:
                tokens.append(token)
    return tokens
