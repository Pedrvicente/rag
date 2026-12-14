"""Local recall@k estimate for development."""

import json


def evaluate_recall(results_path: str,
                    dataset_path: str,
                    k: int) -> float:
    """Return recall@k: share of questions with the correct source in top-k."""

    with open(results_path, encoding="utf-8") as file:
        results = json.load(file)["search_results"]
    with open(dataset_path, encoding="utf-8") as file:
        questions = json.load(file)["rag_questions"]

    if not questions:
        return 0.0

    mine = {r["question_id"]: r["retrieved_sources"][:k] for r in results}

    hits = 0
    for question in questions:
        correct = question["sources"][0]
        for s in mine.get(question["question_id"], []):
            same_file = s["file_path"] == correct["file_path"]
            overlap = (
                s["first_character_index"] < correct["last_character_index"]
                and correct["first_character_index"]
                < s["last_character_index"]
            )
            if same_file and overlap:
                hits += 1
                break

    return hits / len(questions)
