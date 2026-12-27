# Databricks notebook source
# MAGIC %pip install -q "databricks-ai-search>=0.85"

# COMMAND ----------

if "dbutils" in globals():
    dbutils.library.restartPython()

# COMMAND ----------

"""Phase 5, part 1: is the data complete and sensible?

These checks are fast and use no AI. If one fails, the job stops here, before it
spends quota on an evaluation. They also decide whether an evaluation is needed.
"""
import hashlib

SCHEMA = "workspace.docs_ai"
QUESTIONS = "/Volumes/workspace/docs_ai/labels/eval_questions.csv"
MAX_QUARANTINE_SHARE = 0.5

# COMMAND ----------


def find_problems(facts: dict) -> tuple[list[str], list[str]]:
    """Return (problems, warnings). A problem stops the job. A warning does not."""
    problems, warnings = [], []
    if not facts["documents"]:
        problems.append("There are no documents at all.")
    for d in facts["documents"]:
        if not d["elements"]:
            problems.append(f"{d['file']}: no text was read from it. It may be a scanned PDF.")
        elif not d["chunks"]:
            problems.append(f"{d['file']}: it has text but no chunks, so it can't be searched.")
        if not d["guidelines"]:
            warnings.append(f"{d['file']}: no row in gold_guidelines. Look in quarantine.")
    if facts["bad_symbols"]:
        problems.append(f"{facts['bad_symbols']} chunks contain a broken 'at least' sign (\u00b5).")
    if facts["empty_chunks"]:
        problems.append(f"{facts['empty_chunks']} chunks are empty.")
    if facts["indexed"] != facts["chunks"]:
        problems.append(f"The index has {facts['indexed']} rows but gold_chunks has "
                        f"{facts['chunks']}. The search is out of date.")
    total = facts["recommendations"] + facts["quarantined"]
    share = facts["quarantined"] / total if total else 0.0
    if share > MAX_QUARANTINE_SHARE:
        problems.append(f"{share:.0%} of extracted items failed their checks.")
    if facts["failed_calls"]:
        warnings.append(f"{facts['failed_calls']} AI calls failed. The next run tries them again.")
    return problems, warnings


def fingerprint(chunk_ids: list[str], questions: bytes) -> str:
    """A short code that changes when the chunks or the questions change."""
    h = hashlib.sha256("\n".join(sorted(chunk_ids)).encode())
    h.update(questions)
    return h.hexdigest()[:16]


def needs_evaluation(current: str, last: dict, force: bool) -> tuple[bool, str]:
    if force:
        return True, "you asked for one"
    if not last:
        return True, "there has never been one"
    if last["fingerprint"] != current:
        return True, "the documents or questions changed"
    if not last["passed"]:
        return True, "the last one failed"
    return False, "nothing changed since the last one passed"


# COMMAND ----------

if "dbutils" in globals():
    from databricks.ai_search.client import AISearchClient

    dbutils.widgets.text("force_eval", "false", "Evaluate even if nothing changed")
    force = dbutils.widgets.get("force_eval").strip().lower() == "true"

    def one(query):
        return spark.sql(query).collect()[0][0]

    documents = [r.asDict() for r in spark.sql(f"""
        SELECT element_at(split(b.path, '/'), -1) AS file,
               (SELECT count(*) FROM {SCHEMA}.silver_elements e WHERE e.doc_id = b.doc_id) AS elements,
               (SELECT count(*) FROM {SCHEMA}.gold_chunks c WHERE c.doc_id = b.doc_id) AS chunks,
               (SELECT count(*) FROM {SCHEMA}.gold_guidelines g WHERE g.doc_id = b.doc_id) AS guidelines
        FROM {SCHEMA}.bronze_documents b""").collect()]
    index = AISearchClient(disable_notice=True).get_index(index_name=f"{SCHEMA}.chunks_index")
    facts = {
        "documents": documents,
        "chunks": one(f"SELECT count(*) FROM {SCHEMA}.gold_chunks"),
        "empty_chunks": one(f"SELECT count(*) FROM {SCHEMA}.gold_chunks WHERE trim(chunk_text) = ''"),
        "bad_symbols": one(f"SELECT count(*) FROM {SCHEMA}.gold_chunks "
                           "WHERE chunk_text RLIKE '[\u00b5\u03bc] *[0-9]'"),
        "indexed": index.describe().get("status", {}).get("indexed_row_count"),
        "recommendations": one(f"SELECT count(*) FROM {SCHEMA}.gold_recommendations"),
        "quarantined": one(f"SELECT count(*) FROM {SCHEMA}.quarantine_extractions "
                           "WHERE failed_check <> 'ai_call'"),
        "failed_calls": one(f"SELECT count(*) FROM {SCHEMA}.quarantine_extractions "
                            "WHERE failed_check = 'ai_call'"),
    }
    for d in documents:
        print(f"{d['file']}: {d['elements']} elements, {d['chunks']} chunks")
    print(f"Chunks: {facts['chunks']}   In the index: {facts['indexed']}")
    print(f"Recommendations: {facts['recommendations']}   Quarantined: {facts['quarantined']}")

    problems, warnings = find_problems(facts)
    for w in warnings:
        print("WARNING:", w)
    if problems:
        raise RuntimeError("Data checks failed:\n - " + "\n - ".join(problems))
    print("All data checks passed.")

    spark.sql(f"""CREATE TABLE IF NOT EXISTS {SCHEMA}.quality_history (
        fingerprint STRING, setup STRING, correct INT, right_file INT, declined INT,
        passed BOOLEAN, reason STRING, checked_at TIMESTAMP)""")
    ids = [r["chunk_id"] for r in spark.sql(f"SELECT chunk_id FROM {SCHEMA}.gold_chunks").collect()]
    with open(QUESTIONS, "rb") as f:
        current = fingerprint(ids, f.read())
    history = spark.sql(f"""SELECT fingerprint, passed FROM {SCHEMA}.quality_history
                            ORDER BY checked_at DESC LIMIT 1""").collect()
    needed, why = needs_evaluation(current, history[0].asDict() if history else {}, force)
    print(f"Evaluation needed: {'yes' if needed else 'no'}, because {why}.")

    # Later tasks in the job read these two values.
    dbutils.jobs.taskValues.set(key="needs_eval", value="true" if needed else "false")
    dbutils.jobs.taskValues.set(key="fingerprint", value=current)
