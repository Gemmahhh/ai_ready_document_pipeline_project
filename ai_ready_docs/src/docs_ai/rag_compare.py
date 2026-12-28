# Databricks notebook source
# MAGIC %pip install -q "databricks-ai-search>=0.85" "databricks-sdk[openai]" "mlflow[databricks]==3.19.0"

# COMMAND ----------

if "dbutils" in globals():
    dbutils.library.restartPython()

# COMMAND ----------

"""Phase 6, part 2: champion against challenger, on the same questions.

It loads both versions from the registry and scores them with the judge and the
scoring code from evaluate.py. The challenger is promoted only if it passes the rule.
"""
MODEL = "workspace.docs_ai.guideline_rag"
MUST_WIN_BY = 3       # a lead of 1 or 2 questions could be luck
MAX_GROUNDED_DROP = 1

# COMMAND ----------


def decide(champion: dict, challenger: dict) -> tuple[bool, list[str]]:
    """Return (promote?, reasons). Each score is (good answers, answers scored)."""
    reasons = []
    for name in ("correct", "grounded", "declined_when_it_should"):
        if champion[name][1] != challenger[name][1]:
            return False, [f"{name}: a different number of answers was scored. Run it again."]
    if champion["errors"] or challenger["errors"]:
        return False, ["Some answers had errors, so the comparison isn't fair. Run it again."]
    lead = challenger["correct"][0] - champion["correct"][0]
    if lead < MUST_WIN_BY:
        reasons.append(f"correct: the lead is {lead:+d}, but it must be at least +{MUST_WIN_BY}")
    if challenger["declined_when_it_should"][0] < champion["declined_when_it_should"][0]:
        reasons.append("it answers more questions that the documents do not cover")
    drop = champion["grounded"][0] - challenger["grounded"][0]
    if drop > MAX_GROUNDED_DROP:
        reasons.append(f"grounded: {drop} more answers are not supported by the passages")
    return not reasons, reasons


def good(row: dict) -> bool:
    return bool(row["declined"] if row["type"] == "not_in_documents" else row["correct"])


def changes(old: list[dict], new: list[dict]) -> tuple[list[str], list[str]]:
    """Questions that the challenger fixed, and questions that it broke."""
    before = {r["question"]: good(r) for r in old}
    after = {r["question"]: good(r) for r in new}
    both = [q for q in before if q in after]
    return ([q for q in both if after[q] and not before[q]],
            [q for q in both if before[q] and not after[q]])


def load_evaluate():
    """Reuse the scoring code from the evaluate notebook, without running it."""
    import base64
    import importlib.util
    import os
    import tempfile
    from pathlib import Path

    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.workspace import ExportFormat
    path = f"{os.getcwd().removeprefix('/Workspace')}/evaluate"
    code = base64.b64decode(
        WorkspaceClient().workspace.export(path, format=ExportFormat.SOURCE).content)
    file = Path(tempfile.mkdtemp()) / "evaluate_source.py"
    file.write_bytes(code)
    spec = importlib.util.spec_from_file_location("evaluate_source", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# COMMAND ----------

if "dbutils" in globals():
    import mlflow
    import pandas as pd

    dbutils.widgets.dropdown("split", "tune", ["tune", "test"], "1. Questions to use")
    dbutils.widgets.text("judge_model", "databricks-gpt-oss-120b", "2. Judge model")
    split, judge_model = dbutils.widgets.get("split"), dbutils.widgets.get("judge_model").strip()

    mlflow.set_registry_uri("databricks-uc")
    user = spark.sql("SELECT current_user()").collect()[0][0]
    mlflow.set_experiment(f"/Users/{user}/docs-ai-rag")
    client = mlflow.MlflowClient()
    versions = {a: client.get_model_version_by_alias(MODEL, a) for a in ("champion", "challenger")}
    if versions["champion"].version == versions["challenger"].version:
        raise ValueError("The challenger is already the champion. Register a new version first.")

    ev = load_evaluate()
    files = {r["file_name"] for r in spark.sql(
        "SELECT DISTINCT file_name FROM workspace.docs_ai.gold_chunks").collect()}
    questions = ev.read_questions(ev.QUESTIONS)
    problems = ev.find_problems(questions, files)
    if problems:
        raise ValueError("Fix eval_questions.csv first:\n - " + "\n - ".join(problems))
    questions = [q for q in questions if q["split"] == split]
    can = [q for q in questions if q["type"] != "not_in_documents"]
    cannot = [q for q in questions if q["type"] == "not_in_documents"]
    judge = f"databricks:/{judge_model}"

    rows, summary = {}, {}
    for alias, mv in versions.items():
        model = mlflow.pyfunc.load_model(f"models:/{MODEL}/{mv.version}")

        def ask(question, model=model):
            return model.predict(pd.DataFrame({"question": [question]})).iloc[0].to_dict()

        # The same trace shape as in Phase 4: one question in, one answer out.
        @mlflow.trace(name="answer_with_version")
        def answer(question: str) -> dict:
            return ask(question)

        ev.answer = answer
        params = {"split": split, "model_version": mv.version, "judge_model": judge_model,
                  "prompt_version": mv.tags.get("prompt_version", "?")}
        name = f"{split}_{alias}_version{mv.version}"
        print(f"Testing {alias}, version {mv.version} (prompt {params['prompt_version']})")
        rows[alias], _ = ev.evaluate_part(
            can, [ev.Correctness(model=judge), ev.right_file,
                  ev.RetrievalGroundedness(model=judge)], name, params)
        if cannot:
            rows[alias] += ev.evaluate_part(cannot, [ev.declined], f"{name}_unanswerable", params)[0]
        summary[alias] = ev.summarise(rows[alias])

    print(f"\n{split.upper()} QUESTIONS{'':<12}{'champion':>12}{'challenger':>12}")
    for key in ("correct", "right_file", "grounded", "declined_when_it_should",
                "declined_by_mistake"):
        a, b = (summary[s][key] for s in ("champion", "challenger"))
        print(f"  {key:<26}{f'{a[0]} of {a[1]}':>10}{f'{b[0]} of {b[1]}':>12}")
    print(f"  {'typical_seconds':<26}{summary['champion']['typical_seconds']:>10.1f}"
          f"{summary['challenger']['typical_seconds']:>12.1f}")
    errors = {s: summary[s]["errors"] for s in summary}
    if any(errors.values()):
        print(f"\nWARNING: errors in {errors}. Open the runs in MLflow to see why.")
    fixed, broke = changes(rows["champion"], rows["challenger"])
    print(f"\nThe challenger fixed {len(fixed)} and broke {len(broke)}.")

    if split == "tune":
        # Practice questions, so it is fine to study them.
        for title, items in (("FIXED", fixed), ("BROKE", broke)):
            for q in items:
                print(f"\n{title}: {q}")
                for alias in rows:
                    r = next(r for r in rows[alias] if r["question"] == q)
                    print(f"  {alias.upper()}: {r['response']}")
        print("\nThis was practice, so nothing was promoted. Use the test questions to decide.")
    else:
        # The real exam: details stay hidden, so that nobody tunes the prompt to it.
        promote, reasons = decide(summary["champion"], summary["challenger"])
        old, new = versions["champion"].version, versions["challenger"].version
        with mlflow.start_run(run_name=f"decision_version{new}_against_{old}"):
            mlflow.log_params({"champion": old, "challenger": new, "promoted": promote,
                               "fixed": len(fixed), "broke": len(broke),
                               "reasons": "; ".join(reasons)[:500] or "passed every rule"})
            for alias in summary:
                mlflow.log_metric(f"{alias}_correct", summary[alias]["correct"][0])
        if promote:
            client.set_registered_model_alias(MODEL, "previous", old)
            client.set_registered_model_alias(MODEL, "champion", new)
            print(f"\nPROMOTED: version {new} is the new champion. Version {old} is kept as 'previous'.")
        else:
            print(f"\nNOT PROMOTED: version {old} stays champion, because")
            print("\n".join(f" - {r}" for r in reasons))
