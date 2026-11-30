import json
import os
import time
from app.rag import answer
from app.judge import judge

QUESTIONS_FILE = "tests/eval_questions.json"
RESULTS_FILE = "tests/eval_results.json"
PAUSE_SECONDS = 5

def source_found(expected, chunks):
    if expected is None:
        return None
    found = {os.path.basename(c["source"]) for c in chunks}
    expected_files = [e.strip() for e in expected.split("+")]
    return all(e in found for e in expected_files)

def evaluate_one(item):
    text, chunks, usage = answer(item["question"])
    scores = judge(item["question"], chunks, text)
    return {
        "id": item["id"],
        "type": item["type"],
        "question": item["question"],
        "answer": text,
        "retrieved_sources": [os.path.basename(c["source"]) for c in chunks],
        "source_found": source_found(item["expected_source"], chunks),
        "scores": scores,
        "reference": item["reference"],
    }

def summarize(results):
    valid = [r for r in results if "error" not in r["scores"]]
    if not valid:
        print("No valid judge result.")
        return
    for criterion in ["relevance", "faithfulness", "completeness"]:
        mean = sum(r["scores"][criterion] for r in valid) / len(valid)
        print(f"{criterion}: {mean:.2f} / 5")
    checked = [r for r in results if r["source_found"] is not None]
    hits = sum(r["source_found"] for r in checked)
    print(f"retrieval hit rate@6: {hits}/{len(checked)}")
    print(f"judge errors: {len(results) - len(valid)}")


def main():
    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        questions = json.load(f)

    results = []
    for item in questions:
        print(f"[{item['id']}/{len(questions)}] {item['question']}")
        try:
            results.append(evaluate_one(item))
        except Exception as e:
            print(f"   failed: {e}")
        time.sleep(PAUSE_SECONDS)

    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    summarize(results)


if __name__ == "__main__":
    main()