# Databricks notebook source
"""Phase 5, part 2: did quality drop? If it did, fail the job on purpose.

It reads the evaluation that has just run and compares it with your baseline, which
is set in the job file. Small dips are allowed, because AI scores move a little.
"""
SCHEMA = "workspace.docs_ai"
MAX_AGE_MINUTES = 180
MAX_UNSCORED = 2

# COMMAND ----------


def count_scores(rows: list[dict]) -> dict:
    can = [r for r in rows if r["type"] != "not_in_documents"]
    cannot = [r for r in rows if r["type"] == "not_in_documents"]
    return {"correct": sum(r["correct"] is True for r in can),
            "right_file": sum(r["right_file"] is True for r in can),
            "declined": sum(r["declined"] is True for r in cannot),
            "answerable": len(can), "unanswerable": len(cannot),
            "unscored": sum(r["correct"] is None for r in can)
                        + sum(r["declined"] is None for r in cannot)}


def judge_quality(scores: dict, baseline: dict, allowed_drop: int) -> list[str]:
    """Return the reasons to fail. An empty list means that quality held up."""
    if scores["unscored"] > MAX_UNSCORED:
        return [f"{scores['unscored']} answers were not scored, so this result can't be trusted. "
                "Run the job again."]
    return [f"{name}: {scores[name]}, but the baseline is {want} and the lowest allowed "
            f"is {want - allowed_drop}"
            for name, want in baseline.items() if scores[name] < want - allowed_drop]


# COMMAND ----------

if "dbutils" in globals():
    for name, default in (("setup", "hybrid_k5"), ("baseline_correct", ""),
                          ("baseline_right_file", ""), ("baseline_declined", ""),
                          ("allowed_drop", "2"), ("fingerprint", "manual")):
        dbutils.widgets.text(name, default)
    setup = dbutils.widgets.get("setup").strip()
    baseline = {k: int(dbutils.widgets.get(f"baseline_{k}"))
                for k in ("correct", "right_file", "declined")}
    allowed_drop = int(dbutils.widgets.get("allowed_drop"))

    rows = [r.asDict() for r in spark.sql(f"""
        SELECT *, (unix_timestamp(current_timestamp()) - unix_timestamp(evaluated_at)) / 60 AS age
        FROM {SCHEMA}.eval_results
        WHERE setup = '{setup}' AND split = 'test' AND evaluated_at = (
          SELECT max(evaluated_at) FROM {SCHEMA}.eval_results
          WHERE setup = '{setup}' AND split = 'test')""").collect()]
    if not rows or rows[0]["age"] > MAX_AGE_MINUTES:
        raise RuntimeError(f"There is no fresh test evaluation for {setup}. Run evaluate first.")

    scores = count_scores(rows)
    print(f"Correct:           {scores['correct']} of {scores['answerable']} (baseline {baseline['correct']})")
    print(f"Right file found:  {scores['right_file']} of {scores['answerable']} (baseline {baseline['right_file']})")
    print(f"Rightly declined:  {scores['declined']} of {scores['unanswerable']} (baseline {baseline['declined']})")
    reasons = judge_quality(scores, baseline, allowed_drop)

    spark.createDataFrame(
        [(dbutils.widgets.get("fingerprint"), setup, scores["correct"], scores["right_file"],
          scores["declined"], not reasons, "; ".join(reasons))],
        "fingerprint STRING, setup STRING, correct INT, right_file INT, declined INT, "
        "passed BOOLEAN, reason STRING",
    ).selectExpr("*", "current_timestamp() AS checked_at").write.mode("append").saveAsTable(
        f"{SCHEMA}.quality_history")
    if reasons:
        raise RuntimeError("Quality gate failed:\n - " + "\n - ".join(reasons))
    print("Quality gate passed.")
