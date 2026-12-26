# Databricks notebook source
"""Phase 4: is the AI judge any good? Compare its grades with yours.

Step "export"   saves the answers WITHOUT the judge's grade, for you to grade
Step "compare"  reads your grades and measures how often the judge agrees
"""
import csv
import random

SCHEMA = "workspace.docs_ai"
FOLDER = "/Volumes/workspace/docs_ai/labels"
FIELDS = ["id", "question", "expected_facts", "response", "my_grade"]


def agreement(pairs: list[tuple]) -> dict:
    """pairs = (your grade, judge's grade), each True or False."""
    n = len(pairs)
    both_yes = sum(a and b for a, b in pairs)
    both_no = sum(not a and not b for a, b in pairs)
    observed = (both_yes + both_no) / n
    you_yes, judge_yes = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    by_chance = you_yes * judge_yes + (1 - you_yes) * (1 - judge_yes)
    kappa = None if by_chance == 1 else (observed - by_chance) / (1 - by_chance)
    return {"graded": n, "agreement": observed, "kappa": kappa,
            "judge_too_kind": sum(b and not a for a, b in pairs),
            "judge_too_strict": sum(a and not b for a, b in pairs)}


def read_grades(path: str) -> dict:
    raw = open(path, "rb").read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    grades = {}
    for r in csv.DictReader(text.splitlines(keepends=True)):
        g = (r.get("my_grade") or "").strip().lower()
        if g not in ("yes", "no"):
            raise ValueError(f"my_grade must be yes or no. Check: {r.get('question', '')[:80]}")
        grades[r["id"].strip()] = g == "yes"
    return grades


# COMMAND ----------

if "dbutils" in globals():
    import mlflow

    dbutils.widgets.dropdown("step", "export", ["export", "compare"], "1. Step")
    dbutils.widgets.text("setup", "hybrid_k5", "2. Setup to check")
    setup = dbutils.widgets.get("setup").strip()
    latest = [r.asDict() for r in spark.sql(f"""
        SELECT * FROM (
          SELECT *, row_number() OVER (PARTITION BY question ORDER BY evaluated_at DESC) AS n
          FROM {SCHEMA}.eval_results
          WHERE setup = '{setup}' AND split = 'test' AND type <> 'not_in_documents')
        WHERE n = 1""").collect()]
    latest = [r for r in latest if r["correct"] is not None]
    if not latest:
        raise ValueError(f"No scored test answers for {setup}. Run evaluate.py on test first.")

    if dbutils.widgets.get("step") == "export":
        random.Random(7).shuffle(latest)
        with open(f"{FOLDER}/to_grade.csv", "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            for r in latest:
                writer.writerow({"id": r["trace_id"], "question": r["question"],
                                 "expected_facts": r["expected_facts"],
                                 "response": r["response"], "my_grade": ""})
        print(f"Saved {len(latest)} answers to {FOLDER}/to_grade.csv")
    else:
        grades = read_grades(f"{FOLDER}/graded.csv")
        both = [(r, grades[r["trace_id"]]) for r in latest if r["trace_id"] in grades]
        if len(both) != len(grades):
            raise ValueError("Some graded rows don't match the latest run of this setup. "
                             "Run export again if you re-ran the evaluation.")
        result = agreement([(mine, r["correct"]) for r, mine in both])
        user = spark.sql("SELECT current_user()").collect()[0][0]
        mlflow.set_experiment(f"/Users/{user}/docs-ai-rag")
        with mlflow.start_run(run_name=f"judge_check_{setup}"):
            mlflow.log_params({"setup": setup, "judge_model": latest[0]["judge_model"]})
            mlflow.log_metrics({k: float(v) for k, v in result.items() if v is not None})
        print(f"Graded: {result['graded']}")
        print(f"Agreement: {result['agreement']:.0%}")
        print("Kappa: " + ("cannot be worked out, because every grade is the same"
                           if result["kappa"] is None else f"{result['kappa']:.2f}"))
        print(f"Judge said yes, you said no: {result['judge_too_kind']}")
        print(f"Judge said no, you said yes: {result['judge_too_strict']}")
        for r, mine in both:
            if mine != r["correct"]:
                print("\n" + "-" * 80)
                print(f"QUESTION: {r['question']}\nFACTS:    {r['expected_facts']}")
                print(f"ANSWER:   {r['response']}")
                print(f"YOU: {'yes' if mine else 'no'}   JUDGE: {'yes' if r['correct'] else 'no'}")
                print(f"JUDGE'S REASON: {r['judge_reason']}")
