# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "mcp>=2,<3",
#   "databricks-sdk[openai]",
#   "mlflow-skinny==3.19.0",
# ]
# ///
"""Phase 7: let an AI assistant use the WHO guideline data through three tools.

  list_guidelines       which guidelines are there?          (reads gold_guidelines)
  find_recommendations  recommendations about a keyword      (reads gold_recommendations)
  ask_guidelines        a cited answer to a question         (runs rag.py)

The assistant can only read, and only through these tools. It can never send its own SQL.

  Test it yourself:   uv run --script mcp_server/server.py --check
"""
import functools
import os
import sys
import time
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

SCHEMA = "workspace.docs_ai"
MAX_ROWS = 20
STRENGTHS = ("any", "strong", "conditional", "not_stated")
READ_ONLY = ToolAnnotations(read_only_hint=True)

server = MCPServer(
    "guidelines",
    instructions="WHO guideline data for a demo project, not medical advice. Always give the "
                 "document title and page with any answer, so that a person can check it.")

# ---------- Connecting to Databricks ----------


@functools.cache
def workspace():
    """Uses the sign-in saved by 'databricks auth login', so no token is kept in this project."""
    from databricks.sdk import WorkspaceClient
    try:
        client = WorkspaceClient()
        client.current_user.me()
        return client
    except Exception as e:
        raise ToolError("Could not sign in to Databricks. Run 'databricks auth login' in a "
                        f"terminal, then restart Claude Code. Details: {str(e)[:200]}") from e


@functools.cache
def warehouse_id() -> str:
    warehouses = list(workspace().warehouses.list())
    if not warehouses:
        raise ToolError("There is no SQL warehouse in this workspace.")
    return warehouses[0].id


def run_query(statement: str, values: dict) -> list[dict]:
    """Run one of the fixed queries below. Values travel separately from the SQL text."""
    from databricks.sdk.service.sql import StatementParameterListItem, StatementState

    api = workspace().statement_execution
    reply = api.execute_statement(
        statement=statement, warehouse_id=warehouse_id(), wait_timeout="50s",
        parameters=[StatementParameterListItem(name=k, value=str(v)) for k, v in values.items()])
    waiting = (StatementState.PENDING, StatementState.RUNNING)
    for _ in range(60):                       # a sleeping warehouse needs time to start
        if reply.status.state not in waiting:
            break
        time.sleep(2)
        reply = api.get_statement(reply.statement_id)
    if reply.status.state != StatementState.SUCCEEDED:
        detail = reply.status.error.message if reply.status.error else reply.status.state.value
        raise ToolError(f"The query did not finish: {detail}")
    names = [c.name for c in reply.manifest.schema.columns]
    return [dict(zip(names, row)) for row in (reply.result.data_array or [])]


class SearchIndex:
    """Gives rag.py the same search it has in Databricks, using your laptop's sign-in."""

    def __init__(self, name: str):
        self.name = name

    def similarity_search(self, query_text, columns, num_results, query_type, **_):
        reply = workspace().vector_search_indexes.query_index(
            index_name=self.name, columns=columns, query_text=query_text,
            num_results=num_results, query_type=query_type.upper()).as_dict()
        # This route may send numbers as text, such as "2023.0". rag.py needs numbers.
        numbers = [i for i, c in enumerate(reply["manifest"]["columns"])
                   if c["name"] in ("year", "page_start", "page_end")]
        for row in reply.get("result", {}).get("data_array") or []:
            for i in numbers:
                row[i] = float(row[i])
        return reply


@functools.cache
def rag_system():
    """Load the same rag.py that you evaluated. There is no second copy of the logic."""
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    import mlflow
    mlflow.tracing.disable()                  # keep answers fast, and store nothing locally
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "docs_ai"))
    import rag
    rag.index = SearchIndex(rag.INDEX_NAME)
    rag.llm = workspace().serving_endpoints.get_open_ai_client().with_options(max_retries=6)
    return rag


# ---------- Checking what the assistant sends ----------


def clean_text(value: str, name: str, longest: int) -> str:
    value = " ".join(value.split())
    if not value:
        raise ToolError(f"{name} is empty.")
    if len(value) > longest:
        raise ToolError(f"{name} is too long. Use at most {longest} characters.")
    return value


def clean_strength(value: str) -> str:
    value = value.strip().lower()
    if value not in STRENGTHS:
        raise ToolError(f"strength must be one of: {', '.join(STRENGTHS)}.")
    return value


# ---------- The three tools ----------
# The assistant reads each description to decide which tool to use, so they matter.


@server.tool(annotations=READ_ONLY)
def list_guidelines() -> list[dict]:
    """List every WHO guideline in the collection, with its year, topic and file name.

    Use this first when you need to know what the collection covers.
    """
    return run_query(f"""
        SELECT DISTINCT c.title, c.year, c.topic, c.file_name, g.target_population
        FROM {SCHEMA}.gold_chunks c
        LEFT JOIN {SCHEMA}.gold_guidelines g ON g.doc_id = c.doc_id
        ORDER BY c.topic, c.year DESC""", {})


@server.tool(annotations=READ_ONLY)
def find_recommendations(keyword: str, strength: str = "any") -> dict:
    """Find WHO recommendations whose text contains a word or short phrase.

    keyword: one word or short phrase, such as "isoniazid" or "blood loss".
    strength: any, strong, conditional or not_stated.
    Use this to list or filter recommendations. For a question, use ask_guidelines.
    """
    values = {"keyword": clean_text(keyword, "keyword", 60), "strength": clean_strength(strength)}
    rows = run_query(f"""
        SELECT DISTINCT r.text, r.strength, r.certainty, r.population, r.page,
               c.title, c.year, c.file_name
        FROM {SCHEMA}.gold_recommendations r
        JOIN (SELECT DISTINCT doc_id, title, year, file_name FROM {SCHEMA}.gold_chunks) c
          ON c.doc_id = r.doc_id
        WHERE contains(lower(r.text), lower(:keyword))
          AND (:strength = 'any' OR r.strength = :strength)
        ORDER BY c.year DESC, r.page
        LIMIT {MAX_ROWS + 1}""", values)
    return {"recommendations": rows[:MAX_ROWS], "more_available": len(rows) > MAX_ROWS,
            "note": "An AI extracted these rows, and some may be wrong or missing. "
                    "Check the page in the original document."}


@server.tool(annotations=READ_ONLY)
def ask_guidelines(question: str) -> dict:
    """Answer a question using only the WHO guidelines, with document and page citations.

    If "declined" is true, the guidelines do not cover the question. Say so, and do not
    fill the gap from your own knowledge.
    """
    result = rag_system().answer(clean_text(question, "question", 500))
    return {"answer": result["response"], "declined": result["refused"],
            "sources": result["sources"], "warning": result["warning"]}


# ---------- Starting it ----------


def check():
    """Call each tool once and print the results."""
    print("1. list_guidelines")
    for g in list_guidelines():
        print(f"   {g['title']} ({g['year']})")
    print("\n2. find_recommendations('women')")
    found = find_recommendations("women")
    for r in found["recommendations"][:3]:
        print(f"   {r['file_name']} p. {r['page']} | {r['strength']} | {r['text'][:90]}")
    print(f"   {len(found['recommendations'])} shown, more available: {found['more_available']}")
    print("\n3. ask_guidelines")
    for q in ("How should blood loss be measured after a vaginal birth?",
              "What is the capital of France?"):
        reply = ask_guidelines(q)
        print(f"   Q: {q}\n   A: {reply['answer']}")
        for s in reply["sources"]:
            print(f"      [{s['number']}] {s['title']} ({s['year']}), {s['pages']}")
    print("\nAll three tools work.")


if __name__ == "__main__":
    if "--check" in sys.argv:
        try:
            check()
        except ToolError as e:
            sys.exit(f"\nPROBLEM: {e}")
    else:
        server.run()          # talks to the assistant through standard input and output
