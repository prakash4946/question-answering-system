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




class TestSecurityHardening(unittest.TestCase):
    def test_k_validation(self):
        index = BM25Index(["cats sleep", "dogs bark"])
        system = QASystem(["Cats sleep in Oslo."])
        for bad in [0, -1, 1001, 1.5, True, "5"]:
            with self.assertRaises(ValueError, msg=repr(bad)):
                index.search("cats", k=bad)
            with self.assertRaises(ValueError, msg=repr(bad)):
                system.answer("Where do cats sleep?", k=bad)

    def test_bm25_parameter_ranges(self):
        for kwargs in [dict(k1=0), dict(k1=-1), dict(k1=10.5),
                       dict(k1=float("inf")), dict(k1=float("nan")),
                       dict(b=-0.1), dict(b=1.1), dict(b=float("nan"))]:
            with self.assertRaises(ValueError, msg=str(kwargs)):
                BM25Index(["cats sleep"], **kwargs)
        BM25Index(["cats sleep"], k1=10, b=0)   # boundaries OK
        BM25Index(["cats sleep"], k1=0.1, b=1)

    def test_corpus_and_query_caps(self):
        with self.assertRaises(ValueError):
            BM25Index(["x" * 200_001])
        with self.assertRaises(ValueError):
            QASystem(["ok passage", 123])
        index = BM25Index(["cats sleep"])
        with self.assertRaises(ValueError):
            index.search("x" * 10_001)
        # Empty corpus stays clean, not a crash.
        self.assertEqual(BM25Index([]).search("cats"), [])
        self.assertEqual(QASystem([]).answer("Who?")["answer"], "")


if __name__ == "__main__":
    unittest.main()
