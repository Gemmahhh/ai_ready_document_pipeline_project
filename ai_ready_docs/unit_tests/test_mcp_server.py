"""Fast tests for the MCP server. They need no Databricks and no AI."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mcp_server"))

import server


@pytest.fixture
def sent(monkeypatch):
    """Record what would be sent to Databricks, and pretend that 21 rows came back."""
    calls = []

    def fake(statement, values):
        calls.append((statement, values))
        return [{"text": f"row {i}"} for i in range(server.MAX_ROWS + 1)]
    monkeypatch.setattr(server, "run_query", fake)
    return calls


def test_a_keyword_never_becomes_part_of_the_sql(sent):
    attack = "x'); DROP TABLE gold_chunks; --"
    server.find_recommendations(attack)
    statement, values = sent[0]
    assert "DROP TABLE" not in statement
    assert values["keyword"] == attack


def test_results_are_capped(sent):
    reply = server.find_recommendations("women")
    assert len(reply["recommendations"]) == server.MAX_ROWS and reply["more_available"]


def test_bad_input_is_refused(sent):
    for keyword, strength in (("", "any"), ("x" * 61, "any"), ("women", "very strong")):
        with pytest.raises(server.ToolError):
            server.find_recommendations(keyword, strength)
    assert not sent


def test_every_query_only_reads(sent):
    server.list_guidelines()
    server.find_recommendations("women")
    assert all(s.strip().upper().startswith("SELECT") for s, _ in sent)
