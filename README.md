*This project has been created as part of the 42 curriculum by pedde-al.*

# RAG against the machine

## Description

This project is a small **Retrieval-Augmented Generation (RAG)** system that
answers questions about the [vLLM](https://github.com/vllm-project/vllm)
codebase (version 0.10.1).

The goal is to find, for any question, the exact places in the vLLM sources
(files and character ranges) that hold the answer, and then to have a small
language model write an answer grounded in those places.

Overview:

1. **Index**: every `.py`, `.md` and `.txt` file of the vLLM repository is cut
   into chunks, and a BM25 index is built over them.
2. **Retrieve**: a question is tokenized and the BM25 index returns the top-k
   most relevant chunks, as `(file_path, first_character_index,
   last_character_index)` sources.
3. **Generate**: the retrieved chunks are given as context to
   `Qwen/Qwen3-0.6B`, which writes a short answer.

Everything runs on CPU, through a command-line interface built with
[Python Fire](https://github.com/google/python-fire).

## Instructions

### Requirements

- Python 3.11 or later
- [uv](https://docs.astral.sh/uv/)
- The vLLM 0.10.1 sources in `data/raw/` and the question datasets in
  `data/datasets/` (not stored in the repository)
- A few GB of free disk space: the first answer downloads the model weights
  from Hugging Face

### Installation

```bash
make install        # runs: uv sync
```

### Makefile rules

| Rule               | What it does                                                    |
|--------------------|-----------------------------------------------------------------|
| `make install`     | Install the dependencies with `uv sync`                         |
| `make run ARGS=…`  | Run the CLI: `uv run python -m src $(ARGS)`                     |
| `make debug ARGS=…`| Run the CLI inside `pdb`                                        |
| `make clean`       | Remove `__pycache__`, `.mypy_cache` and `.pytest_cache`         |
| `make lint`        | `flake8 .` and `mypy .` with the flags required by the subject  |
| `make lint-strict` | `flake8 .` and `mypy . --strict`                                |

Pipeline shortcuts (optional; `K` defaults to 10, `MOULINETTE` to `./moulinette`):

| Rule            | What it does                                                          |
|-----------------|-----------------------------------------------------------------------|
| `make index`    | Build the index with `--max_chunk_size 2000`                          |
| `make search`   | `search_dataset` on the docs and code datasets, saved under `data/output/search_results/UnansweredQuestions` |
| `make eval`     | Score both search results with the moulinette (`--k $(K) --max_context_length 2000`) |
| `make evaluate` | Same, with the local `evaluate` command (quick estimate)              |
| `make answer`   | `answer_dataset` on the search results (`ANSWER_SETS="docs code"` by default) |
| `make pipeline` | `index`, then `search`, then `eval`                                   |

### Commands

All commands are run as `uv run python -m src <command>` (or
`make run ARGS="<command> …"`).

| Command          | Purpose                                                        |
|------------------|----------------------------------------------------------------|
| `index`          | Chunk `data/raw/` and save the index to `data/processed/`      |
| `search`         | Print the top-k sources for one question                       |
| `search_dataset` | Search every question of a dataset and save the results        |
| `answer`         | Answer one question and print the sources used                 |
| `answer_dataset` | Answer every question of a search results file                 |
| `evaluate`       | Print a local recall@k estimate (the moulinette is the reference) |

All input and output paths are CLI arguments; nothing is hard-coded except the
defaults (`data/raw`, `data/processed`).

## System architecture

```
                 index                         search / search_dataset
data/raw/ ──► indexer.py ──► data/processed/ ──► retriever.py ──► sources (JSON)
              find_files      chunks.json          tokenize            │
              chunk_file      BM25 index files     BM25 top-k          │
                                                                       ▼
                                          answer / answer_dataset
                                  sources ──► retriever.sources_to_chunks
                                                 (re-reads the text)
                                                       │
                                                       ▼
                                  generator.py: build_context + Qwen3-0.6B
                                                       │
                                                       ▼
                                                answer (JSON / stdout)
```

| Module         | Role                                                                 |
|----------------|----------------------------------------------------------------------|
| `__main__.py`  | `RagCLI` class exposed with Fire; argument checks and error handling |
| `models.py`    | Pydantic models for every data exchanged between stages              |
| `indexer.py`   | Finds the files, cuts them into chunks, saves chunks and outputs     |
| `retriever.py` | Tokenizer, index loading, BM25 search, dataset loading               |
| `generator.py` | Model loading, context building, answer generation                   |
| `evaluator.py` | Local recall@k, for quick checks during development                  |

The stages only talk to each other through the pydantic models
(`Chunk`, `MinimalSource`, `StudentSearchResults`,
`StudentSearchResultsAndAnswer`…), so every file read or written is validated.
`answer_dataset` does not need the index: it reads the search results file and
re-reads the text of each source from disk.

## Chunking strategy

Each file is cut into **fixed-size, non-overlapping chunks of
`max_chunk_size` characters** (2000 by default, the maximum allowed). The last
chunk of a file is shorter.

`max_chunk_size` must be between **100 and 2000**. The upper bound is the
moulinette's `--max_context_length`. The lower bound rejects 0 and negative
values (a step of 0 would crash the chunking loop, a negative one would
produce no chunks), and chunks under 100 characters would cut most code lines
and identifiers in half, giving BM25 too little text per chunk to rank.

Measured with the moulinette (`--k 10 --max_context_length 2000`), on the
public datasets:

| `max_chunk_size` | Chunks  | Docs R@1 | Docs R@5 | Docs R@10 | Code R@1 | Code R@5 | Code R@10 |
|------------------|---------|----------|----------|-----------|----------|----------|-----------|
| **2000**         | 11 015  | **0.59** | 0.82     | **0.89**  | **0.313**| **0.566**| **0.596** |
| 1000             | 21 087  | **0.59** | **0.83** | 0.88      | 0.273    | 0.495    | 0.545     |
| 500              | 41 210  | 0.57     | 0.77     | 0.83      | 0.222    | 0.374    | 0.434     |

**2000 was kept** because it is the only size that passes both targets
(docs ≥ 0.80 and code ≥ 0.50 at recall@5). 1000 is one point better on docs
recall@5, but drops code recall@5 to 0.495, under the threshold. Smaller
chunks hurt code questions most: a function and the words that describe it
end up in different chunks, so neither one matches the whole query.

Why this approach:

- **It matches the evaluation.** The moulinette accepts sources of up to 2000
  characters (`--max_context_length 2000`), and a retrieved source counts as
  correct as soon as it overlaps the reference span (IoU of 0.05). Large chunks
  have more chances to cover the right region.
- **Exact character offsets.** Chunks are cut directly on the raw text, so
  `first_character_index` and `last_character_index` are always exact
  positions in the original file, as the output format requires.
- **Simple and fast.** The whole corpus (1969 files, 11 015 chunks) is
  indexed in about 4 seconds.

Files that cannot be read as UTF-8 are skipped with a warning.

## Retrieval method

Retrieval is **lexical, with BM25** (library
[`bm25s`](https://github.com/xhluca/bm25s)):

- **Tokenization**: text is lower-cased and split on `\w+` (letters, digits
  and `_`). This keeps code identifiers such as `max_model_len` or
  `enable_lora` as single tokens, which matters for code questions.
- **Ranking**: BM25 scores each chunk by how often the query terms appear in
  it, weighted by how rare each term is in the corpus (IDF) and normalised by
  chunk length. The top-k chunks by score are returned.
- **Filtering**: chunks with a score of 0 (no query term at all) are dropped,
  so the system never returns unrelated sources.

## Performance analysis

Measured on an Apple Silicon laptop (CPU only):

| Requirement (subject)                      | Target    | Measured                    |
|--------------------------------------------|-----------|-----------------------------|
| Indexing time, whole corpus                | ≤ 5 min   | ~4.4 s (1969 files)         |
| Retrieval, 200 questions                   | ≤ 90 s    | ~5.2 s (2 × ~2.6 s for 100 questions, start-up included) |
| Recall@5, docs questions (moulinette)      | ≥ 0.80    | **0.82**                    |
| Recall@5, code questions (moulinette)      | ≥ 0.50    | **0.566**                   |

Docs questions are easier for BM25: their wording is close to the
documentation text. Code questions often use different words than the code
(e.g. "how is the cache freed" vs. a function called `evict`), which is the
main weakness of a purely lexical method.

Answer generation is the slow part: about **4 s per question** on CPU with
`max_new_tokens=128`, once the model is loaded.

## Design decisions

- **BM25 instead of embeddings**: no extra model, fast on CPU, and strong on
  exact identifiers (function, class and parameter names), which are common in
  questions about a codebase.
- **`float32` on CPU**: loading the model in `bfloat16` was about 5 times
  slower on CPU (20.7 s vs. 4.0 s per question), because CPUs have little
  native `bfloat16` support.
- **`max_new_tokens=128`**: the prompt asks for at most 4 sentences, so 128
  tokens are enough, and they cap the worst-case generation time.
- **Context limit of 6000 characters (~3 chunks)**: tested against 10000
  (~5 chunks). The larger context fixed one answer (the correct source was
  ranked 4th) but broke two others: the 0.6B model picked a wrong URL from the
  extra text and stopped following the "I don't know" rule. More context
  brings more noise than a small model can handle.
- **Strict system prompt**: answer in the first sentence, use only the
  context, name exact parameters/functions, and say "I don't know based on the
  provided context." when the answer is not there. Qwen3's thinking mode is
  disabled (`enable_thinking=False`) to get direct answers.
- **Pydantic models** for all inputs and outputs, so a malformed file is
  rejected with a clear message.
- **Clear error messages**: missing or invalid files, wrong JSON format, a
  missing index, invalid arguments and write errors are caught and
  reported with a one-line `Error: …` message, including errors while
  loading the model (no network on the first download, missing weights).

## Challenges faced

- **Slow generation on CPU**: answers took ~20 s each. Measuring showed that
  `bfloat16` was the cause; switching to `float32` brought it down to ~4 s.
- **Typing the model with transformers 5**: `PreTrainedModel` no longer
  inherits from `GenerationMixin`, so mypy refused `model.generate(...)`. The
  model is now typed as `GenerationMixin`, and `load_model` checks it with
  `isinstance`, which also turns a non-generative model into a clean error.
- **Lint on the whole repository**: `flake8 .` and `mypy .` also scanned the
  vLLM sources in `data/` (mypy stops on duplicate module names there).
  `.flake8` and `[tool.mypy]` in `pyproject.toml` exclude `data/`, `.venv/` and
  `moulinette-2/`, so the exact commands from the subject work unchanged.
- **Code questions**: lexical search is weaker when the question does not
  reuse the words of the code. The tokenizer keeps identifiers such as
  `max_model_len` whole, so questions that name them still match exactly.
- **Off-topic questions**: "What is my name?" retrieved test files containing
  prompts like "Hello, my name is...", and the 0.6B model answered with a name
  from the context instead of refusing. Repeating the "I don't know" rule at
  the end of the user message, right after the question, fixed it: small
  models pay more attention to the last instructions they read.

## Example usage

```bash
# 0. Or run index + search + moulinette for both datasets at once
make pipeline

# 1. Build the index (once)
uv run python -m src index --max_chunk_size 2000

# 2. Search a single question
uv run python -m src search "How do I enable LoRA adapters in vLLM?" --k 5

# 3. Answer a single question
uv run python -m src answer "How do I enable LoRA adapters in vLLM?" --k 5

# 4. Search a whole dataset
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions

# 5. Score it with the moulinette
./moulinette evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000

# 6. Generate answers for the whole dataset
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Example output of `search`:

```
data/raw/vllm-0.10.1/docs/features/lora.md 2000 4000
data/raw/vllm-0.10.1/docs/features/lora.md 14000 15148
...
```

## Resources

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks* (2020): https://arxiv.org/abs/2005.11401
- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and
  Beyond* (2009)
- `bm25s` documentation: https://github.com/xhluca/bm25s
- Hugging Face Transformers documentation: https://huggingface.co/docs/transformers
- Qwen3-0.6B model card: https://huggingface.co/Qwen/Qwen3-0.6B
- Pydantic documentation: https://docs.pydantic.dev
- Python Fire: https://github.com/google/python-fire
- uv documentation: https://docs.astral.sh/uv/

### How AI was used

AI (Claude) was used throughout the project, as a guide and to write parts of
the code:

- **Design**: AI guided me step by step through the design of the pipeline:
  BM25 for retrieval, the chunking strategy, the system prompt (written by the
  AI at my request) and the model settings (the idea of testing `float32`
  instead of `bfloat16` came from the AI).
- **Code**: AI wrote parts of the code, in particular the error handling of
  the CLI, the Makefile, the lint configuration and the typing fixes for
  mypy (including the `GenerationMixin` issue).
- **Documentation**: AI drafted this README.

I implemented and tested each step, ran the measurements (generation time,
recall with the moulinette) and made the final decisions based on them.
