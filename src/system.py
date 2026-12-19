"""BM25 retrieval + extractive span reader, from scratch.

Stage 1 (retriever): Okapi BM25 over an inverted index built in pure
Python.  Stage 2 (reader): candidate answer spans are typed spans in
the top passage (capitalised name/city spans, 4-digit years); each is
scored by question-type compatibility plus overlap between the
question's content words and the span's surrounding context window,
weighted by inverse document frequency.  This mirrors the classic
retrieve-then-read QA pipeline without any ML library.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

_TOKEN = re.compile(r"[A-Za-z0-9]+")
STOPWORDS = set(
    "a an the is are was were did do does in on at of to for who where "
    "when which what whom whose how many much".split()
)


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN.findall(text)]


def content_words(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


class BM25Index:
    """Okapi BM25 with configurable k1 / b."""

    def __init__(self, documents: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [tokenize(d) for d in documents]
        self.n = len(self.docs)
        self.doc_len = [len(d) for d in self.docs]
        self.avg_len = sum(self.doc_len) / max(self.n, 1)
        self.tf = [Counter(d) for d in self.docs]
        df: Counter = Counter()
        for d in self.docs:
            df.update(set(d))
        self.idf = {
            term: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }
        self.postings: dict[str, list[int]] = defaultdict(list)
        for doc_id, d in enumerate(self.docs):
            for term in set(d):
                self.postings[term].append(doc_id)

    def score(self, query_terms: list[str], doc_id: int) -> float:
        total = 0.0
        dl = self.doc_len[doc_id]
        for term in query_terms:
            tf = self.tf[doc_id].get(term, 0)
            if not tf:
                continue
            denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avg_len)
            total += self.idf.get(term, 0.0) * tf * (self.k1 + 1) / denom
        return total

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        terms = content_words(query)
        candidates: set[int] = set()
        for term in terms:
            candidates.update(self.postings.get(term, []))
        scored = [(doc_id, self.score(terms, doc_id)) for doc_id in candidates]
        scored.sort(key=lambda pair: -pair[1])
        return scored[:k]


# ------------------------------------------------------------- span reader
_CAP_SPAN = re.compile(r"\b(?:[A-Z][a-z]+)(?: [A-Z][a-z]+)*\b")
_YEAR = re.compile(r"\b(?:18|19|20)\d{2}\b")
_SENTENCE_START = {"In", "Today", "The", "She", "He"}


def candidate_spans(passage: str) -> list[tuple[str, int, str]]:
    """Return (text, char_offset, kind) typed candidate spans.

    kind is 'year' for 4-digit years, 'person' for two-token
    capitalised spans and 'place' for one-token capitalised spans.
    This typing is a heuristic suited to the synthetic corpus.
    """
    spans: list[tuple[str, int, str]] = []
    for match in _YEAR.finditer(passage):
        spans.append((match.group(), match.start(), "year"))
    for match in _CAP_SPAN.finditer(passage):
        text = match.group()
        words = text.split()
        if words[0] in _SENTENCE_START:
            words = words[1:]
            if not words:
                continue
            text = " ".join(words)
        kind = "person" if len(words) >= 2 else "place"
        spans.append((text, match.start(), kind))
    return spans


def question_type(question: str) -> str:
    q = question.lower()
    if q.startswith("who"):
        return "person"
    if q.startswith("when"):
        return "year"
    if q.startswith("where") or "which city" in q:
        return "place"
    return "any"


class SpanReader:
    """Scores typed candidate spans against the question."""

    def __init__(self, index: BM25Index, window: int = 60):
        self.index = index
        self.window = window

    def answer(self, question: str, passage: str) -> tuple[str, float]:
        qtype = question_type(question)
        q_terms = set(content_words(question))
        best_text, best_score = "", -1e18
        seen: dict[str, float] = {}
        for text, offset, kind in candidate_spans(passage):
            if qtype != "any" and kind != qtype:
                continue
            if text.lower() in question.lower():
                continue  # answer is not echoed in the question here
            context = passage[max(0, offset - self.window):
                              offset + len(text) + self.window]
            ctx_terms = set(content_words(context))
            score = sum(self.index.idf.get(t, 1.0)
                        for t in q_terms & ctx_terms)
            # Slight preference for spans whose type matches exactly.
            score += 0.5 if kind == qtype else 0.0
            if score > seen.get(text, -1e18):
                seen[text] = score
            if seen[text] > best_score:
                best_text, best_score = text, seen[text]
        return best_text, best_score


class QASystem:
    def __init__(self, passages: list[str]):
        self.passages = passages
        self.index = BM25Index(passages)
        self.reader = SpanReader(self.index)

    def answer(self, question: str, k: int = 5) -> dict:
        hits = self.index.search(question, k=k)
        if not hits:
            return {"answer": "", "passage_id": -1, "retrieved": []}
        top_id, top_score = hits[0]
        answer, span_score = self.reader.answer(question, self.passages[top_id])
        return {"answer": answer, "passage_id": top_id,
                "retrieval_score": round(top_score, 4),
                "span_score": round(span_score, 4),
                "retrieved": [doc_id for doc_id, _ in hits]}


def exact_match(prediction: str, gold: str) -> float:
    norm = lambda s: " ".join(tokenize(s))  # noqa: E731
    return float(norm(prediction) == norm(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred, ref = Counter(tokenize(prediction)), Counter(tokenize(gold))
    overlap = sum((pred & ref).values())
    if not overlap:
        return 0.0
    p, r = overlap / sum(pred.values()), overlap / sum(ref.values())
    return 2 * p * r / (p + r)
