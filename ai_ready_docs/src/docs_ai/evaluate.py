# Databricks notebook source
# MAGIC %pip install -q "databricks-ai-search>=0.85" "databricks-sdk[openai]" "mlflow[databricks]==3.19.0"

# COMMAND ----------

if "dbutils" in globals():
    dbutils.library.restartPython()

# COMMAND ----------

SKIP_RESTART = True      # tells rag.py that Python has already restarted

# COMMAND ----------

# MAGIC %run ./rag

# COMMAND ----------

"""Phase 4: score the question answering, and log every score to MLflow.

For each setup it answers the same questions, then scores them two ways:
  by code   did the search find the right file? did it decline when it should?
  by judge  a second AI compares each answer with your expected facts
"""
import csv
import datetime
import math
import os
import time

os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] = "2"     # slow and steady, to avoid rate limits

import mlflow
from mlflow.entities import SpanType
from mlflow.genai.scorers import (Correctness, RetrievalGroundedness,
                                  RetrievalSufficiency, scorer)

QUESTIONS = "/Volumes/workspace/docs_ai/labels/eval_questions.csv"

SETUPS = {
    "no_search":     {"retrieval": "none",   "k": 0,  "rerank": False},
    "vector_k5":     {"retrieval": "ann",    "k": 5,  "rerank": False},
    "hybrid_k5":     {"retrieval": "hybrid", "k": 5,  "rerank": False},
    "hybrid_k10":    {"retrieval": "hybrid", "k": 10, "rerank": False},
    "hybrid_rerank": {"retrieval": "hybrid", "k": 5,  "rerank": True},
}
TARGETS = {"single_fact": 10, "condition": 8, "table": 4, "comparison": 3,
           "not_in_documents": 5}

# COMMAND ----------

# ---------- Read and check your questions ----------


def split_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(";") if part.strip()]


def read_questions(path: str) -> list[dict]:
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:           # some Excel versions save in this format
        text = raw.decode("cp1252")
    rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items() if isinstance(v, str)}
            for r in csv.DictReader(text.splitlines(keepends=True))]
    return [{"line": n, "split": r.get("split", "").lower(), "type": r.get("type", "").lower(),
             "question": r.get("question", ""),
             "expected_facts": split_list(r.get("expected_facts", "")),
             "expected_files": split_list(r.get("expected_files", ""))}
            for n, r in enumerate(rows, 2) if any(r.values())]


def find_problems(questions: list[dict], known_files: set) -> list[str]:
    problems, seen = [], set()
    for q in questions:
        where = f"Row {q['line']}"
        if q["split"] not in ("tune", "test"):
            problems.append(f"{where}: split must be tune or test")
        if q["type"] not in TARGETS:
            problems.append(f"{where}: type must be one of {', '.join(TARGETS)}")
        if not q["question"]:
            problems.append(f"{where}: the question is empty")
        if q["question"].lower() in seen:
            problems.append(f"{where}: this question appears twice")
        seen.add(q["question"].lower())
        if q["type"] == "not_in_documents":
            if q["expected_facts"] or q["expected_files"]:
                problems.append(f"{where}: leave facts and files empty for not_in_documents")
        else:
            if not q["expected_facts"]:
                problems.append(f"{where}: expected_facts is empty")
            if not q["expected_files"]:
                problems.append(f"{where}: expected_files is empty")
        for name in q["expected_files"]:
            if name not in known_files:
                problems.append(f"{where}: no indexed file is called {name}")
    return problems


# COMMAND ----------

# ---------- Scores made by code ----------


@scorer
def right_file(expectations, trace) -> bool:
    """Did the search return a file that holds the answer? Comparisons need every file."""
    spans = trace.search_spans(span_type=SpanType.RETRIEVER)
    found = {d["metadata"]["doc_uri"] for s in spans for d in (s.outputs or [])}
    wanted = set(expectations["expected_files"])
    return wanted <= found if expectations["needs_all_files"] else bool(wanted & found)


@scorer
def declined(outputs) -> bool:
    return bool(outputs["refused"])


def likely_range(good: int, total: int) -> str:
    """95% Wilson range: where the true score could plausibly be."""
    if not total:
        return "-"
    z, p = 1.96, good / total
    mid = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return f"{max(0, mid - half):.0%} to {min(1, mid + half):.0%}"


# COMMAND ----------

# ---------- Run one setup ----------

RESULT_COLS = ("setup STRING, split STRING, type STRING, question STRING, "
               "expected_facts STRING, response STRING, declined BOOLEAN, right_file BOOLEAN, "
               "correct BOOLEAN, grounded BOOLEAN, enough_context BOOLEAN, judge_reason STRING, "
               "error STRING, seconds DOUBLE, trace_id STRING, run_id STRING, "
               "answer_model STRING, judge_model STRING, prompt_version STRING, "
               "evaluated_at TIMESTAMP")
NAMES = {"correctness": "correct", "retrieval_groundedness": "grounded",
         "retrieval_sufficiency": "enough_context", "right_file": "right_file"}


def as_bool(value):
    if value is None or isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("yes", "true", "1", "1.0")


def evaluate_part(questions, scorers, run_name, params):
    """Answer and score one group of questions in one MLflow run."""
    data = [{"inputs": {"question": q["question"]},
             **({"expectations": {"expected_facts": q["expected_facts"],
                                  "expected_files": q["expected_files"],
                                  "needs_all_files": q["type"] == "comparison"}}
                if q["expected_facts"] else {})} for q in questions]
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        result = mlflow.genai.evaluate(data=data, predict_fn=answer, scorers=scorers)
    by_question = {q["question"]: q for q in questions}
    # Results can take a moment to become searchable, so wait for all of them.
    for _ in range(12):
        traces = mlflow.search_traces(run_id=run.info.run_id, return_type="list")
        if len(traces) >= len(questions):
            break
        time.sleep(5)
    else:
        print(f"WARNING: only {len(traces)} of {len(questions)} results were found.")
    rows = []
    for trace in traces:
        root = trace.data.spans[0]
        q = by_question.get((root.inputs or {}).get("question"))
        if q is None:
            continue
        out = root.outputs if isinstance(root.outputs, dict) else {}
        row = {"type": q["type"], "question": q["question"],
               "expected_facts": "; ".join(q["expected_facts"]),
               "response": out.get("response"), "declined": out.get("refused"),
               "right_file": None, "correct": None, "grounded": None, "enough_context": None,
               "judge_reason": None, "error": None if out else "no answer was produced",
               "seconds": (trace.info.execution_duration or 0) / 1000,
               "trace_id": trace.info.trace_id, "run_id": run.info.run_id}
        for a in trace.info.assessments:
            if a.name not in NAMES or getattr(a, "feedback", None) is None:
                continue
            if a.error:
                row["error"] = f"{a.name}: {a.error.error_message}"
            else:
                row[NAMES[a.name]] = as_bool(a.value)
            if a.name == "correctness":
                row["judge_reason"] = a.rationale
        rows.append(row)
    return rows, run.info.run_id


def summarise(rows: list[dict]) -> dict:
    """Counts of good results out of the results that were scored."""
    can = [r for r in rows if r["type"] != "not_in_documents"]
    cannot = [r for r in rows if r["type"] == "not_in_documents"]

    def count(items, column):
        scored = [r[column] for r in items if r[column] is not None]
        return sum(scored), len(scored)

    times = sorted(r["seconds"] for r in rows)
    return {"correct": count(can, "correct"), "right_file": count(can, "right_file"),
            "enough_context": count(can, "enough_context"), "grounded": count(can, "grounded"),
            "declined_when_it_should": count(cannot, "declined"),
            "declined_by_mistake": count(can, "declined"),
            "typical_seconds": times[len(times) // 2] if times else 0.0,
            "errors": sum(1 for r in rows if r["error"])}


def run_setup(name: str, questions: list[dict], split: str, judge_model: str):
    SETTINGS.update(SETUPS[name])
    judge = f"databricks:/{judge_model}"
    params = {**SETUPS[name], "split": split, "answer_model": ANSWER_MODEL,
              "judge_model": judge_model, "prompt_version": PROMPT_VERSION}
    can = [q for q in questions if q["type"] != "not_in_documents"]
    cannot = [q for q in questions if q["type"] == "not_in_documents"]
    scorers = [Correctness(model=judge)]
    if SETUPS[name]["retrieval"] != "none":
        scorers += [right_file, RetrievalGroundedness(model=judge),
                    RetrievalSufficiency(model=judge)]
    rows, main_run = [], None
    if can:
        part, main_run = evaluate_part(can, scorers, f"{split}_{name}", params)
        rows += part
    if cannot:
        part, run_id = evaluate_part(cannot, [declined], f"{split}_{name}_unanswerable", params)
        rows += part
        main_run = main_run or run_id
    summary = summarise(rows)
    client = mlflow.MlflowClient()
    for key, value in summary.items():
        if isinstance(value, tuple):
            if value[1]:
                client.log_metric(main_run, f"summary_{key}", value[0] / value[1])
                client.log_metric(main_run, f"summary_{key}_out_of", value[1])
        else:
            client.log_metric(main_run, f"summary_{key}", float(value))
    now = datetime.datetime.now()
    rows = [{**r, "setup": name, "split": split, "answer_model": ANSWER_MODEL,
             "judge_model": judge_model, "prompt_version": PROMPT_VERSION,
             "evaluated_at": now} for r in rows]
    return rows, summary


def show_summary(name: str, summary: dict):
    print(f"\n=== {name} ===")
    for key, value in summary.items():
        if isinstance(value, tuple):
            if value[1]:
                print(f"  {key:26} {value[0]:>2} of {value[1]:<3} (likely {likely_range(*value)})")
        else:
            print(f"  {key:26} {value:.1f}" if key == "typical_seconds"
                  else f"  {key:26} {value}")


def likely_cause(r: dict) -> str:
    """Follow the pipeline in order: the first stage that failed is the one to fix."""
    if r["type"] == "not_in_documents":
        return "WRITING: it should have declined, but it answered"
    if r["right_file"] is None:
        return "NO SEARCH: the model did not know this by itself"
    if not r["right_file"]:
        return "SEARCH: it did not find the right document"
    if r["enough_context"] is False:
        return "SEARCH: right document, but the chunks lacked the facts"
    if r["declined"]:
        return "WRITING: it declined, although the chunks had the facts"
    return "WRITING or JUDGE: the chunks had the facts, so read the answer and decide"


def show_failures(rows: list[dict]):
    bad = [r for r in rows if (not r["declined"] if r["type"] == "not_in_documents"
                               else not r["correct"])]
    print(f"\n=== {len(bad)} answers to look at ===")
    for r in bad:
        print(f"\nQUESTION: {r['question']}  ({r['type']})")
        print(f"CAUSE:    {r['error'] or likely_cause(r)}")
        print(f"EXPECTED: {r['expected_facts'] or 'to decline'}")
        print(f"ANSWER:   {r['response']}")
        print(f"JUDGE:    {r['judge_reason'] or '-'}")


# COMMAND ----------

# ---------- Is the judge working at all? ----------


def test_judge(judge_model: str):
    """Give the judge one right and one wrong answer, where we already know the result."""
    judge = Correctness(model=f"databricks:/{judge_model}")
    facts = {"expected_facts": ["Treatment lasts at least 36 months"]}
    question = {"question": "How long does the treatment last?"}
    for text, expected in (("It should be given for 36 months or longer.", True),
                           ("It should be given for 6 months.", False)):
        result = judge(inputs=question, outputs={"response": text}, expectations=facts)
        if result.error:
            raise RuntimeError(f"The judge failed: {result.error.error_message}")
        if as_bool(result.value) != expected:
            raise RuntimeError(f"The judge got an easy example wrong: {text!r}. Try another model.")
    print(f"Judge {judge_model} is working: it passed the right answer and failed the wrong one.")


# COMMAND ----------

if "dbutils" in globals():
    dbutils.widgets.dropdown("split", "tune", ["tune", "test"], "1. Questions to use")
    dbutils.widgets.text("setups", "hybrid_k5", "2. Setups, separated by commas")
    dbutils.widgets.text("judge_model", "databricks-gpt-oss-120b", "3. Judge model")
    split = dbutils.widgets.get("split")
    setups = [s.strip() for s in dbutils.widgets.get("setups").split(",") if s.strip()]
    judge_model = dbutils.widgets.get("judge_model").strip()

    unknown = [s for s in setups if s not in SETUPS]
    if unknown:
        raise ValueError(f"Unknown setup {unknown}. Choose from {list(SETUPS)}")
    everything = read_questions(QUESTIONS)
    known = {r["file_name"] for r in spark.table(f"{SCHEMA}.gold_chunks")
             .select("file_name").distinct().collect()}
    problems = find_problems(everything, known)
    if problems:
        raise ValueError("Fix these in eval_questions.csv first:\n" + "\n".join(problems))
    questions = [q for q in everything if q["split"] == split]
    if not questions:
        raise ValueError(f"No questions are marked {split}.")
    print(f"{len(questions)} {split} questions:")
    for kind, target in TARGETS.items():
        n = sum(q["type"] == kind for q in questions)
        print(f"  {kind:18} {n}" + (f"  (aim for {target})" if split == "test" else ""))
    test_judge(judge_model)

    spark.sql(f"CREATE TABLE IF NOT EXISTS {SCHEMA}.eval_results ({RESULT_COLS})")
    order = [c.split()[0] for c in RESULT_COLS.split(", ")]
    summaries = {}
    for name in setups:
        rows, summaries[name] = run_setup(name, questions, split, judge_model)
        # Save after each setup, so finished work survives if a later one stops.
        (spark.createDataFrame([tuple(r[c] for c in order) for r in rows], RESULT_COLS)
            .write.mode("append").saveAsTable(f"{SCHEMA}.eval_results"))
    for name, summary in summaries.items():
        show_summary(name, summary)
    if len(setups) == 1:
        show_failures(rows)
    print("\nDetails are in the eval_results table and in the docs-ai-rag experiment.")
