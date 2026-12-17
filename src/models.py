"""Pydantic data models exchanged between the RAG pipeline stages."""

import uuid

from pydantic import BaseModel, Field


class MinimalSource(BaseModel):
    """A location in the corpus: a file and a character range."""

    file_path: str
    first_character_index: int
    last_character_index: int


class Chunk(MinimalSource):
    """A piece of a corpus file stored in the index."""

    text: str


class IndexedChunk(Chunk):
    """A stored chunk together with the tokens used for retrieval."""

    tokens: list[str]


class CorpusIndex(BaseModel):
    """The persisted representation of one indexed corpus."""

    max_chunk_size: int = Field(gt=0, le=2000)
    chunks: list[IndexedChunk]


class UnansweredQuestion(BaseModel):
    """A question without an answer."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its answer and ground-truth sources."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset of RAG questions, answered or not."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Sources retrieved for a single question."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Retrieved sources plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output of the search_dataset command."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of the answer_dataset command."""

    search_results: list[MinimalAnswer]
    k: int
