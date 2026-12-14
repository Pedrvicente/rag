PYTHON	= uv run python
MAIN	= src
ARGS	?=
# ---------- Atalhos do pipeline (opcionais) ----------
DATASETS   = data/datasets
SEARCH_OUT = data/output/search_results/UnansweredQuestions
ANSWER_OUT = data/output/search_results_and_answer/UnansweredQuestions
ANSWER_SETS ?= docs code
K          ?= 10
MOULINETTE ?= ./moulinette

MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
             --disallow-untyped-defs --check-untyped-defs

.PHONY: install run debug clean lint lint-strict

install:
	uv sync


.PHONY: index search eval answer pipeline

index:
	$(PYTHON) -m $(MAIN) index --max_chunk_size 2000

search:
	for d in docs code; do \
		$(PYTHON) -m $(MAIN) search_dataset \
			--dataset_path $(DATASETS)/UnansweredQuestions/dataset_$${d}_public.json \
			--k $(K) --save_directory $(SEARCH_OUT); \
	done

answer:
	for d in $(ANSWER_SETS); do \
		$(PYTHON) -m $(MAIN) answer_dataset \
			--student_search_results_path $(SEARCH_OUT)/dataset_$${d}_public.json \
			--save_directory $(ANSWER_OUT); \
	done

evaluate:
	for d in docs code; do \
		echo "===== $$d ====="; \
		$(PYTHON) -m $(MAIN) evaluate \
			--student_search_results_path $(SEARCH_OUT)/dataset_$${d}_public.json \
			--dataset_path $(DATASETS)/AnsweredQuestions/dataset_$${d}_public.json; \
	done

eval:
	for d in docs code; do \
		$(MOULINETTE) evaluate_student_search_results \
			$(SEARCH_OUT)/dataset_$${d}_public.json \
			$(DATASETS)/AnsweredQuestions/dataset_$${d}_public.json \
			--k $(K) --max_context_length 2000; \
	done

pipeline: index search eval

run:
	$(PYTHON) -m $(MAIN) $(ARGS)

debug:
	$(PYTHON) -m pdb -m $(MAIN) $(ARGS)

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -prune -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache

lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
