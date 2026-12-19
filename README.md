# Question Answering System: BM25 Retrieval + Span Reader

A classic retrieve-then-read extractive QA pipeline implemented from
scratch (standard library only): Okapi BM25 retrieval over an
inverted index, then a typed candidate-span reader.

## Problem

Given a question and a passage collection, find the relevant passage
and extract the exact answer span (who / where / when questions).

## Approach

- **Synthetic dataset** (`src/data.py`): 120 passages about fictional
  people who founded fictional organisations in fictional cities in a
  given year, each with distractor people/cities/years. 480 questions
  (who founded X, where is Y based, when did Y found X, …) whose
  answers are exact passage spans. Synthetic so retrieval and reading
  can be measured without external corpora.
- **Retriever** (`src/system.py`): BM25 (k1=1.5, b=0.75) with an
  inverted index; IDF computed from the collection.
- **Reader**: candidate spans are typed (two-token capitalised =
  person, one-token capitalised = place, 4-digit = year). Spans are
  filtered by question type and scored by IDF-weighted overlap
  between question content words and the span's context window —
  which is what separates the founder from the mentor, the base city
  from the study city, and the founding year from the retirement year.
- **Metrics**: retrieval recall@1/@5, exact-match, token-F1
  (SQuAD-style), broken down by question type.

## How to run

```bash
pip install -r requirements.txt   # core is stdlib only
python3 demo.py                   # evaluates, writes results.json
python3 -m unittest discover -s tests
```

## Actual results (from `demo.py`, 120 passages / 480 questions)

| Metric | Value |
|---|---|
| Retrieval recall@1 | 1.000 |
| Retrieval recall@5 | 1.000 |
| Exact-match | **1.000** |
| Token-F1 | 1.000 |
| EM by type (who/where/when) | 1.000 / 1.000 / 1.000 |

Perfect scores are expected here and should not be over-read: the
corpus is templated, entity names in questions uniquely identify
passages, and answer types are cleanly separable. The value of the
project is the working pipeline and the distractor handling, not the
headline number. Example Q&A is in `results.json`.

## Limitations

- Templated synthetic data; real QA (SQuAD, Natural Questions) has
  paraphrasing, ambiguous types, and answers that are not clean
  capitalised spans.
- The reader's span typing is a heuristic suited to this corpus; a
  learned reader (e.g. a transformer span head) would be needed for
  open-domain text.
- Single-hop questions only; no answer verification or abstention.
