"""Run BM25 + span-reader QA over the synthetic dataset.

Writes results.json with retrieval recall@1/@5, exact-match and
token-F1 (overall and by question type).
"""
import json
from collections import defaultdict
from pathlib import Path

from src.data import generate_dataset
from src.system import QASystem, exact_match, token_f1


def main() -> None:
    passages, questions = generate_dataset(n_passages=120, seed=11)
    system = QASystem([p.text for p in passages])

    ems, f1s, recall1, recall5 = [], [], [], []
    by_type: dict[str, list[float]] = defaultdict(list)
    examples = []
    for q in questions:
        result = system.answer(q.text, k=5)
        em = exact_match(result["answer"], q.answer)
        ems.append(em)
        f1s.append(token_f1(result["answer"], q.answer))
        recall1.append(float(bool(result["retrieved"]) and result["retrieved"][0] == q.pid))
        recall5.append(float(q.pid in result["retrieved"]))
        by_type[q.qtype].append(em)
        if len(examples) < 3:
            examples.append({"question": q.text, "gold": q.answer,
                             "predicted": result["answer"],
                             "passage_id": result["passage_id"]})

    mean = lambda v: round(sum(v) / len(v), 4)  # noqa: E731
    results = {
        "data": "synthetic fictional passages; who/where/when span questions",
        "n_passages": len(passages),
        "n_questions": len(questions),
        "retrieval_recall_at_1": mean(recall1),
        "retrieval_recall_at_5": mean(recall5),
        "exact_match": mean(ems),
        "token_f1": mean(f1s),
        "exact_match_by_type": {t: mean(v) for t, v in sorted(by_type.items())},
        "examples": examples,
    }
    Path("results.json").write_text(json.dumps(results, indent=2))
    print(f"Retrieval R@1={results['retrieval_recall_at_1']:.3f} "
          f"R@5={results['retrieval_recall_at_5']:.3f}")
    print(f"Exact-match={results['exact_match']:.3f}  "
          f"token-F1={results['token_f1']:.3f}")
    for ex in examples:
        print(f"Q: {ex['question']}  ->  {ex['predicted']} (gold: {ex['gold']})")
    print("Wrote results.json")


if __name__ == "__main__":
    main()
