"""Command-line interface (Python Fire) for the RAG system."""

import fire
from .indexer import (
    chunk_file,
    find_files,
    path_words,
    save_chunks,
    save_output,
)
from .models import (
    Chunk,
    MinimalAnswer,
    MinimalSearchResults,
    StudentSearchResults,
    StudentSearchResultsAndAnswer,
)
from .retriever import (
    load_dataset,
    load_index,
    load_search_results,
    search_chunks,
    search_engine,
    sources_to_chunks,
    tokenize,
)
from .generator import load_model, generate_answer
from .evaluator import evaluate_recall
from tqdm import tqdm
from pydantic import ValidationError
import bm25s
import json


class RagCLI:
    """Command-line interface for the RAG system."""

    def search(self,
               query: str,
               k: int = 10,
               processed_dir: str = "data/processed") -> None:
        """Return the top-k sources for a single query."""

        query = str(query)
        if not query.strip():
            print("Error: The query cannot be empty")
            return
        if not isinstance(k, int) or isinstance(k, bool):
            print("Error: K must be an integer")
            return
        if k <= 0:
            print("Error: K must be a positive integer")
            return

        try:
            chunks, retriever = load_index(processed_dir)
        except FileNotFoundError:
            print(f"Error: no index found in {processed_dir}. "
                  "Run the 'index' command first.")
            return

        sources = search_engine(query, k, chunks, retriever)
        if not sources:
            print("No relevant sources found.")
            return

        for s in sources:
            print(s.file_path, s.first_character_index, s.last_character_index)

    def index(self,
              raw_dir: str = "data/raw",
              processed_dir: str = "data/processed",
              max_chunk_size: int = 2000) -> None:
        """Ingest data/raw/ and build the index under data/processed/."""

        if (not isinstance(max_chunk_size, int)
                or isinstance(max_chunk_size, bool)):
            print("Error: max_chunk_size must be an integer")
            return
        elif max_chunk_size < 100 or max_chunk_size > 2000:
            print("Error: max_chunk_size must be between 100 and 2000")
            return

        files = find_files(raw_dir)
        if not files:
            print(f"Error: no .py, .md or .txt files found in {raw_dir}")
            return

        chunks: list[Chunk] = []
        for file in tqdm(files):
            chunks.extend(chunk_file(file, max_chunk_size))

        tokens = [
            tokenize(path_words(chunk.file_path) + " " + chunk.text)
            if chunk.file_path.endswith(".py")
            else tokenize(chunk.text)
            for chunk in chunks
        ]
        retriever = bm25s.BM25()
        retriever.index(tokens)
        try:
            save_chunks(chunks, processed_dir)
            retriever.save(processed_dir)
        except OSError as error:
            print(f"Error: could not save the index to {processed_dir}: "
                  f"{error}")
            return

        print(f"Ingestion complete! Indices saved under {processed_dir}/")
        print(f"{len(files)} files, {len(chunks)} chunks")

    def search_dataset(
        self, dataset_path: str,
        save_directory: str,
        processed_dir: str = "data/processed",
        k: int = 10,
    ) -> None:
        """Run search over a whole dataset.

        Writes a StudentSearchResults JSON file.
        """

        if not isinstance(k, int) or isinstance(k, bool):
            print("Error: K must be an integer")
            return
        if k <= 0:
            print("Error: K must be a positive integer")
            return

        result: list[MinimalSearchResults] = []
        try:
            questions = load_dataset(dataset_path)
        except FileNotFoundError:
            print(f"Error: file not found: {dataset_path}")
            return
        except json.JSONDecodeError:
            print(f"Error: {dataset_path} is not valid JSON")
            return
        except ValidationError:
            print(f"Error: {dataset_path} does not have the expected format")
            return

        try:
            chunks, retriever = load_index(processed_dir)
        except FileNotFoundError:
            print(f"Error: no index found in {processed_dir}. "
                  "Run the 'index' command first.")
            return

        for item in tqdm(questions.rag_questions):
            question = item.question
            question_id = item.question_id
            sources = search_engine(question, k, chunks, retriever)
            result.append(
                MinimalSearchResults(
                    question_id=question_id,
                    question=question,
                    retrieved_sources=sources
                    )
            )

        output = StudentSearchResults(search_results=result, k=k)
        try:
            save_output(output, dataset_path, save_directory)
        except OSError as error:
            print(f"Error: could not save results to {save_directory}: "
                  f"{error}")
            return
        print(f"Saved student_search_results to {save_directory}")

    def answer(self,
               query: str,
               k: int = 10,
               processed_dir: str = "data/processed") -> None:
        """Answer a single query using the retrieved context."""

        query = str(query)
        if not query.strip():
            print("Error: The query cannot be empty")
            return
        if not isinstance(k, int) or isinstance(k, bool):
            print("Error: K must be an integer")
            return
        if k <= 0:
            print("Error: K must be a positive integer")
            return

        try:
            chunks, retriever = load_index(processed_dir)
        except FileNotFoundError:
            print(f"Error: no index found in {processed_dir}. "
                  "Run the 'index' command first.")
            return

        list_of_chunks = search_chunks(query, k, chunks, retriever)
        if not list_of_chunks:
            print("No relevant chunks found.")
            return

        try:
            tokenizer, model = load_model()
        except (OSError, ValueError) as error:
            print(f"Error: could not load the model ({error})")
            return
        response = generate_answer(query, list_of_chunks, tokenizer, model)

        print(response)
        print("\nSources:")
        for s in list_of_chunks:
            print(s.file_path, s.first_character_index, s.last_character_index)

    def answer_dataset(
        self, student_search_results_path: str, save_directory: str
    ) -> None:
        """Generate answers for a dataset.

        Produces a StudentSearchResultsAndAnswer JSON file.
        """

        answers: list[MinimalAnswer] = []
        path = student_search_results_path
        try:
            results = load_search_results(path)
        except FileNotFoundError:
            print(f"Error: file not found: {path}")
            return
        except json.JSONDecodeError:
            print(f"Error: {path} is not valid JSON")
            return
        except ValidationError:
            print(f"Error: {path} does not have the expected format")
            return

        try:
            tokenizer, model = load_model()
        except (OSError, ValueError) as error:
            print(f"Error: could not load the model ({error})")
            return

        for item in tqdm(results.search_results):
            chunks = sources_to_chunks(item.retrieved_sources)
            answer = generate_answer(item.question, chunks, tokenizer, model)
            answers.append(
                MinimalAnswer(
                    question_id=item.question_id,
                    question=item.question,
                    retrieved_sources=item.retrieved_sources,
                    answer=answer
                )
            )

        output = StudentSearchResultsAndAnswer(
            search_results=answers, k=results.k
        )
        try:
            save_output(output, student_search_results_path, save_directory)
        except OSError as error:
            print(f"Error: could not save results to {save_directory}: "
                  f"{error}")
            return
        print(f"Saved student_search_results_and_answer to {save_directory}")

    def evaluate(
        self, student_search_results_path: str, dataset_path: str
    ) -> None:
        """Report your own recall@k against a ground-truth dataset.

        For your own testing.
        """

        try:
            for k in (1, 3, 5, 10):
                r = evaluate_recall(
                    student_search_results_path, dataset_path, k
                )
                print(f"Recall@{k}: {r:.3f}")
        except (OSError, json.JSONDecodeError, KeyError) as error:
            print(f"Error: could not evaluate ({error})")


if __name__ == "__main__":
    fire.Fire(RagCLI)
