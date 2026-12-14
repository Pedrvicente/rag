"""Pydantic models exchanged between the pipeline stages."""

from pydantic import BaseModel, Field
from typing import List
import uuid


class MinimalSource(BaseModel):
    """A location in the corpus: a file and a character range in it."""

    file_path: str
    first_character_index: int
    last_character_index: int


class UnansweredQuestion(BaseModel):
    """A question from a dataset, with a unique id."""

    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A question with its reference sources and answer (ground truth)."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """A dataset file: the list of questions to search or evaluate."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """The sources retrieved for one question."""

    question_id: str
    question: str
    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """The sources retrieved for one question, plus the generated answer."""

    answer: str


class StudentSearchResults(BaseModel):
    """Output of search_dataset: the search results for every question."""

    search_results: List[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Output of answer_dataset: search results and answers."""

    search_results: List[MinimalAnswer]
    k: int


class Chunk(MinimalSource):
    """A piece of a file: its source location plus its text."""
    text: str
