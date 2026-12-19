import unittest

from src.data import generate_dataset
from src.system import (BM25Index, QASystem, candidate_spans, exact_match,
                        question_type, token_f1)


class TestBM25(unittest.TestCase):
    def test_relevant_document_ranks_first(self):
        index = BM25Index(["cats sleep all day", "dogs bark at night",
                           "cats and dogs are pets"])
        hits = index.search("cats sleep", k=2)
        self.assertEqual(hits[0][0], 0)

    def test_idf_rare_term_higher(self):
        index = BM25Index(["common rare", "common other", "common third"])
        self.assertGreater(index.idf["rare"], index.idf["common"])


class TestReader(unittest.TestCase):
    def test_candidate_span_types(self):
        spans = candidate_spans("In 2001, Amara Berg founded Cobalt in Oslo.")
        kinds = {(text, kind) for text, _off, kind in spans}
        self.assertIn(("2001", "year"), kinds)
        self.assertIn(("Amara Berg", "person"), kinds)
        self.assertIn(("Oslo", "place"), kinds)

    def test_question_type(self):
        self.assertEqual(question_type("Who founded X?"), "person")
        self.assertEqual(question_type("When did it happen?"), "year")
        self.assertEqual(question_type("Where is she based?"), "place")


class TestEndToEnd(unittest.TestCase):
    def test_answers_most_questions(self):
        passages, questions = generate_dataset(n_passages=60, seed=11)
        system = QASystem([p.text for p in passages])
        em = sum(exact_match(system.answer(q.text)["answer"], q.answer)
                 for q in questions) / len(questions)
        self.assertGreater(em, 0.7)

    def test_metrics(self):
        self.assertEqual(exact_match("Oslo", "oslo"), 1.0)
        self.assertAlmostEqual(token_f1("Amara Berg", "Amara"), 2 / 3)


if __name__ == "__main__":
    unittest.main()
