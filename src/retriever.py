"""Tokenization, BM25 search and dataset loading."""

import re
from .models import MinimalSource, Chunk, RagDataset, StudentSearchResults
from .indexer import load_chunks
import bm25s
import json


def tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens. Returns a list of words"""
    return re.findall(r"\w+", text.lower())


def load_index(processed_dir: str) -> tuple[list[Chunk], bm25s.BM25]:
    """Load the chunks and the BM25 index saved under processed_dir."""

    chunks = load_chunks(processed_dir)
    retriever = bm25s.BM25.load(processed_dir)
    return chunks, retriever


def search_chunks(query: str,
                  k: int,
                  chunks: list[Chunk],
                  retriever: bm25s.BM25) -> list[Chunk]:
    """Return the top-k chunks for a query."""

    k = min(k, len(chunks))
    query_tokens = tokenize(query)
    result, scores = retriever.retrieve([query_tokens], k=k)

    return [
        chunks[position]
        for position, score in zip(result[0], scores[0])
        if score > 0
    ]


def search_engine(query: str,
                  k: int,
                  chunks: list[Chunk],
                  retriever: bm25s.BM25) -> list[MinimalSource]:
    """Return the top-k sources for a query."""

    found = search_chunks(query, k, chunks, retriever)

    return [
        MinimalSource(
            file_path=c.file_path,
            first_character_index=c.first_character_index,
            last_character_index=c.last_character_index,
        )
        for c in found
    ]


def load_dataset(dataset_path: str) -> RagDataset:
    """Load and validate a dataset of questions from a JSON file."""

    with open(dataset_path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return RagDataset.model_validate(data)


def source_text(source: MinimalSource) -> str:
    """Return the text a source points to."""

    try:
        with open(source.file_path, 'r', encoding="utf-8") as file:
            text = file.read()
    except (UnicodeDecodeError, OSError) as error:
        print(f"Warning: skipping {source.file_path}: {error}")
        return ""

    return text[source.first_character_index:source.last_character_index]


def sources_to_chunks(sources: list[MinimalSource]) -> list[Chunk]:
    """Turn sources into chunks by reading their text from disk."""

    return [
        Chunk(
            file_path=s.file_path,
            first_character_index=s.first_character_index,
            last_character_index=s.last_character_index,
            text=source_text(s)
        )
        for s in sources
    ]


def load_search_results(path: str) -> StudentSearchResults:
    """Load a StudentSearchResults JSON file."""

    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
    return StudentSearchResults.model_validate(data)
