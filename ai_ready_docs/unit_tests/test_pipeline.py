"""Fast tests for the pipeline's own logic. They need no Databricks and no AI."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "docs_ai"))

import chunk_index
import data_checks
import extract
import parse_pdfs
import quality_gate
import rag

INFO = {"title": "TB guide", "topic": "tb", "year": 2020}


def element(pos, kind, text, page):
    return {"doc_id": "D", "element_pos": pos, "element_type": kind,
            "content": text, "pdf_page": page}


# ---------- Reading the PDFs ----------

def test_broken_at_least_sign_is_repaired():
    assert parse_pdfs.clean("aged \u00b5 12 months") == "aged \u2265 12 months"
    assert parse_pdfs.clean("5 \u00b5g") == "5 \u00b5g"      # micrograms stay as they are


# ---------- Extraction checks ----------

def test_invented_quote_is_rejected():
    source = "WHO recommends that blood loss be measured with a calibrated drape."
    assert extract.is_grounded("blood loss be measured with a calibrated", source)
    assert not extract.is_grounded("everyone should take two aspirin daily", source)


def test_younger_and_older_children_are_not_merged():
    a = "Children aged < 5 years who are household contacts should get treatment"
    b = "Children aged \u2265 5 years who are household contacts should get treatment"
    assert not extract.same_advice(a, b)


def test_json_is_read_from_a_code_fence():
    reply = "```json\n" + json.dumps({"recommendations": []}) + "\n```"
    assert extract.read_json(reply) == {"recommendations": []}


# ---------- Chunking ----------

def test_outdated_pages_never_reach_the_search():
    made = chunk_index.chunk_document(
        [element(0, "text", "Current advice", 17), element(1, "text", "OLD advice", 51)],
        "tb_prevention_2020.pdf", INFO)
    text = " ".join(c["chunk_text"] for c in made)
    assert "Current advice" in text and "OLD advice" not in text


def test_both_notebooks_skip_the_same_pages():
    assert extract.EXCLUDE_PAGES == chunk_index.EXCLUDE_PAGES


def test_references_are_skipped():
    made = chunk_index.chunk_document(
        [element(0, "text", "Advice", 1), element(1, "section_header", "References", 2),
         element(2, "text", "Smith 2010", 2)], "a.pdf", INFO)
    assert "Smith" not in " ".join(c["chunk_text"] for c in made)


def test_big_table_repeats_its_header():
    rows = "".join(f"<tr><td>drug{i}</td><td>{'x' * 80}</td></tr>" for i in range(200))
    pieces = chunk_index.split_table(f"<table><tr><td>Drug</td><td>Dose</td></tr>{rows}</table>")
    assert len(pieces) > 1 and all(p.startswith("Drug | Dose") for p in pieces)


# ---------- Answers ----------

def test_citations_and_refusals_are_recognised():
    assert rag.cited_numbers("Yes [2]. Also [1, 3].") == [1, 2, 3]
    assert rag.is_refusal("The documents do not cover this.")
    assert not rag.is_refusal("Treatment lasts 36 months [1].")


# ---------- Data checks and quality gate ----------

GOOD = {"documents": [{"file": "a.pdf", "elements": 9, "chunks": 3, "guidelines": 1}],
        "bad_symbols": 0, "empty_chunks": 0, "chunks": 3, "indexed": 3,
        "recommendations": 10, "quarantined": 2, "failed_calls": 0}


def test_good_data_passes():
    assert data_checks.find_problems(GOOD) == ([], [])


def test_out_of_date_index_is_a_problem():
    problems, _ = data_checks.find_problems({**GOOD, "indexed": 2})
    assert len(problems) == 1


def test_evaluation_is_skipped_only_when_nothing_changed():
    passed, failed = ({"fingerprint": "abc", "passed": p} for p in (True, False))
    assert not data_checks.needs_evaluation("abc", passed, False)[0]
    assert data_checks.needs_evaluation("xyz", passed, False)[0]
    assert data_checks.needs_evaluation("abc", failed, False)[0]
    assert data_checks.needs_evaluation("abc", passed, True)[0]


def test_gate_allows_a_small_dip_but_not_a_big_one():
    baseline = {"correct": 18, "right_file": 23, "declined": 5}
    scores = {"correct": 16, "right_file": 23, "declined": 5, "unscored": 0}
    assert quality_gate.judge_quality(scores, baseline, 2) == []
    assert quality_gate.judge_quality({**scores, "correct": 15}, baseline, 2)


def test_gate_does_not_trust_a_half_finished_evaluation():
    scores = {"correct": 25, "right_file": 25, "declined": 5, "unscored": 6}
    assert quality_gate.judge_quality(scores, {"correct": 18}, 2)
