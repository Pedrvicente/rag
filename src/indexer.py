"""Find, chunk and save the corpus files."""

from pathlib import Path
from .models import Chunk
from pydantic import BaseModel
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
import json


def find_files(folder: str) -> list[str]:
    """Return the paths of all .py, .md and .txt files under folder."""
    paths: list[str] = []
    for files in Path(folder).rglob("*"):
        if files.is_file():
            if files.suffix in {".py", ".md", ".txt"}:
                paths.append(str(files))

    return paths


GENERIC_PATH_WORDS = {"data", "raw", "vllm", "vllm-0.10.1", "py"}


def path_words(file_path: str) -> str:
    """Return the important words of a file path, without generic ones."""

    parts = Path(file_path).with_suffix("").parts
    return " ".join(p for p in parts if p not in GENERIC_PATH_WORDS)


def chunk_python(path: str, text: str, max_chunk_size: int) -> list[Chunk]:
    """Split Python code at class and function boundaries."""

    chunks: list[Chunk] = []
    splitter = RecursiveCharacterTextSplitter.from_language(
        language=Language.PYTHON,
        chunk_size=max_chunk_size,
        chunk_overlap=0,
        add_start_index=True,
    )

    for doc in splitter.create_documents([text]):
        start = doc.metadata["start_index"]
        end = start + len(doc.page_content)
        chunks.append(Chunk(file_path=path, first_character_index=start,
                            last_character_index=end,
                            text=doc.page_content))
    return chunks


def chunk_file(path: str, max_chunk_size: int) -> list[Chunk]:
    """Split a file into chunks: by functions/classes for .py, fixed-size
       otherwise."""
    chunks: list[Chunk] = []

    try:
        with open(path, 'r', encoding="utf-8") as file:
            text = file.read()
    except (UnicodeDecodeError, OSError) as error:
        print(f"Warning: skipping {path}: {error}")
        return []

    if path.endswith(".py"):
        return chunk_python(path, text, max_chunk_size)

    for start in range(0, len(text), max_chunk_size):
        end = min(start + max_chunk_size, len(text))
        chunks.append(
            Chunk(
                file_path=path,
                first_character_index=start,
                last_character_index=end,
                text=text[start:end],
            )
        )
    return chunks


def save_chunks(chunks: list[Chunk], processed_dir: str) -> None:
    """Save the chunks under processed_dir."""

    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    file_path = Path(processed_dir)/"chunks.json"
    with open(file_path, "w", encoding="utf-8") as file:
        dic = [chunk.model_dump() for chunk in chunks]
        json.dump(dic, file)


def save_output(output: BaseModel,
                dataset_path: str,
                save_directory: str) -> None:
    """Save the output under save_directory."""

    Path(save_directory).mkdir(parents=True, exist_ok=True)
    file_path = Path(save_directory)/Path(dataset_path).name
    with open(file_path, 'w', encoding="utf-8") as file:
        json.dump(output.model_dump(), file, indent=2)


def load_chunks(processed_dir: str) -> list[Chunk]:
    """Load the chunks saved under processed_dir."""

    file_path = Path(processed_dir)/"chunks.json"
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)
        chunks = [Chunk.model_validate(d) for d in data]
    return chunks
