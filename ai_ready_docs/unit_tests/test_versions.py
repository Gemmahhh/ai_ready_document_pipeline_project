"""Fast tests for versions and promotion. They need no Databricks and no AI."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "docs_ai"))

import rag
import rag_compare
import rag_register

CHAMPION = {"correct": (18, 25), "grounded": (24, 25), "declined_when_it_should": (5, 5), "errors": 0}


def test_rag_uses_a_registered_prompt():
    """If you change the prompt in rag.py, it must also be saved in PROMPTS."""
    assert rag.SYSTEM_PROMPT == rag_register.PROMPTS[rag.PROMPT_VERSION]


def test_every_prompt_knows_how_to_decline():
    assert all(rag.REFUSAL in p for p in rag_register.PROMPTS.values())


def test_a_partial_answer_is_not_a_refusal():
    assert not rag.is_refusal("Two recommendations [2]. Not found in the passages: the 2025 count.")


def test_a_small_lead_is_not_enough():
    assert not rag_compare.decide(CHAMPION, {**CHAMPION, "correct": (20, 25)})[0]
    assert rag_compare.decide(CHAMPION, {**CHAMPION, "correct": (21, 25)})[0]


def test_a_riskier_version_is_never_promoted():
    better = {**CHAMPION, "correct": (24, 25)}
    assert not rag_compare.decide(CHAMPION, {**better, "declined_when_it_should": (4, 5)})[0]
    assert not rag_compare.decide(CHAMPION, {**better, "grounded": (20, 25)})[0]


def test_a_half_finished_comparison_is_refused():
    assert not rag_compare.decide(CHAMPION, {**CHAMPION, "correct": (24, 24)})[0]


def test_fixed_and_broken_questions_are_counted():
    def rows(a, b):
        return [{"question": "a", "type": "table", "correct": a, "declined": False},
                {"question": "b", "type": "table", "correct": b, "declined": False}]
    assert rag_compare.changes(rows(False, True), rows(True, False)) == (["a"], ["b"])
