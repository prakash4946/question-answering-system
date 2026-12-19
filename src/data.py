"""Synthetic passage-QA dataset.

Passages describe fictional people who founded fictional organisations
in fictional cities in a given year.  Each passage yields who / where /
when questions whose answers are exact spans of the passage.  The data
is synthetic by design so retrieval and span-reading behaviour can be
measured without external corpora.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

_FIRST = ["Amara", "Bruno", "Clara", "Dmitri", "Esme", "Felix", "Greta",
          "Hiro", "Ines", "Jonas", "Kira", "Lucas", "Mina", "Nils", "Opal",
          "Pablo", "Ruth", "Silas", "Tomas", "Uma", "Vera", "Wendell",
          "Yuki", "Zara"]
_LAST = ["Adeyemi", "Berg", "Conti", "Dvorak", "Ellis", "Fontaine", "Greco",
         "Haugen", "Ibarra", "Jensen", "Kovac", "Lindqvist", "Marsh",
         "Nagy", "Ortiz", "Pillai", "Quinn", "Rivas", "Sato", "Toth",
         "Urbano", "Vidal", "Wozniak", "Xu"]
_ORG_A = ["Cobalt", "Fernwood", "Glacier", "Harbor", "Ionwave", "Juniper",
          "Kestrel", "Lumen", "Marble", "Nimbus", "Onyx", "Pioneer",
          "Quartz", "Redwood", "Summit", "Tundra", "Umbra", "Velvet",
          "Willow", "Zephyr"]
_ORG_B = ["Dynamics", "Capital", "Mining", "Logistics", "Telecom", "Retail",
          "Aerospace", "Studios", "Insurance", "Cloud", "Security", "Rail",
          "Robotics", "Health", "Energy", "Foods", "Media", "Bank",
          "Airlines", "Software"]
_CITIES = ["Amsterdam", "Boston", "Cairo", "Dublin", "Florence", "Geneva",
           "Helsinki", "Istanbul", "Jakarta", "Kyoto", "Lima", "Montreal",
           "Naples", "Ottawa", "Porto", "Riga", "Sydney", "Portland",
           "Denver", "Lisbon"]
_PROFESSIONS = ["engineer", "architect", "chemist", "designer", "physicist",
                "botanist", "cartographer", "linguist"]
_FIELDS = ["renewable energy", "medical devices", "urban transport",
           "ocean research", "food production", "space technology",
           "water treatment", "education software"]


@dataclass
class Passage:
    pid: int
    text: str
    person: str
    org: str
    city: str
    year: str


@dataclass
class Question:
    qid: int
    text: str
    answer: str
    pid: int
    qtype: str  # who | where | when


def generate_dataset(n_passages: int = 120, seed: int = 11):
    """Return (passages, questions) with unique person/org combinations."""
    rng = random.Random(seed)
    persons = [f"{f} {l}" for f in _FIRST for l in _LAST]
    orgs = [f"{a} {b}" for a in _ORG_A for b in _ORG_B]
    rng.shuffle(persons)
    rng.shuffle(orgs)
    passages: list[Passage] = []
    questions: list[Question] = []
    for pid in range(n_passages):
        person, org = persons[pid], orgs[pid]
        city = rng.choice(_CITIES)
        year = str(rng.randint(1985, 2023))
        profession, field = rng.choice(_PROFESSIONS), rng.choice(_FIELDS)
        mentor = persons[n_passages + pid]  # distractor person
        other_city = rng.choice([c for c in _CITIES if c != city])
        other_year = str(rng.randint(1960, 1984))  # distractor year
        text = (
            f"{person} is a {profession} based in {city}. "
            f"In {year}, {person} founded {org}, a company working on {field}. "
            f"{person} had earlier studied in {other_city} under {mentor}, "
            f"who retired in {other_year}. "
            f"Today {org} employs hundreds of people in {city}."
        )
        passages.append(Passage(pid, text, person, org, city, year))
        qs = [
            (f"Who founded {org}?", person, "who"),
            (f"Where is {person} based?", city, "where"),
            (f"When did {person} found {org}?", year, "when"),
            (f"In which city does {org} employ hundreds of people?", city, "where"),
        ]
        for text_q, answer, qtype in qs:
            questions.append(Question(len(questions), text_q, answer, pid, qtype))
    return passages, questions
