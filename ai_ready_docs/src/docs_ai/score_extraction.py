# Databricks notebook source
"""Phase 2: compare what the AI extracted with your own labels, and log to MLflow.

Precision: of the recommendations the AI found, how many are real?
Recall:    of the real recommendations, how many did the AI find?
"""
import csv
import re

SCHEMA = "workspace.docs_ai"
LABELS = "/Volumes/workspace/docs_ai/labels/recommendation_labels.csv"
MANIFEST = "/Volumes/workspace/docs_ai/labels/manifest.csv"
SAME = 0.6     # how alike two texts must be, from 0 to 1, to count as the same item
SCORER_VERSION = "2"   # logged, so you never compare scores made in different ways


def tokens(text: str) -> set:
    """Words and numbers. '< 5' and '≥ 5' stay different, because the sign matters."""
    text = re.sub(r"([<>≤≥])\s*(\d)", r"\1\2", (text or "").lower())
    return set(re.findall(r"[<>≤≥]?\d+|[a-z]+", text))


def similar(a: str, b: str) -> float:
    """Mostly: how much of the shorter text appears in the longer one?

    A small part of the score rewards similar length, to choose between close rivals.
    """
    x, y = tokens(a), tokens(b)
    if min(len(x), len(y)) < 4:
        return 0.0
    shared = len(x & y)
    return 0.8 * shared / min(len(x), len(y)) + 0.2 * shared / len(x | y)


def match(labels: list[dict], found: list[dict]) -> list[tuple]:
    """Pair each label with its closest extracted item. Each is used once."""
    pairs = sorted(((similar(l["text"], f["text"]), i, j)
                    for i, l in enumerate(labels) for j, f in enumerate(found)
                    if l["file_name"] == f["file_name"]), reverse=True)
    used_l, used_f, out = set(), set(), []
    for score, i, j in pairs:
        if score >= SAME and i not in used_l and j not in used_f:
            out.append((labels[i], found[j]))
            used_l.add(i)
            used_f.add(j)
    return out


def score(labels: list[dict], found: list[dict]) -> dict:
    files = {l["file_name"] for l in labels}
    found = [f for f in found if f["file_name"] in files]   # only labelled files
    pairs = match(labels, found)
    n = len(pairs)
    return {
        "labelled": len(labels), "extracted": len(found), "matched": n,
        "precision": n / len(found) if found else 0.0,
        "recall": n / len(labels) if labels else 0.0,
        "strength_accuracy": sum(l["strength"] == f["strength"] for l, f in pairs) / n if n else 0.0,
        "certainty_accuracy": sum(l["certainty"] == f["certainty"] for l, f in pairs) / n if n else 0.0,
    }


def read_csv(path: str) -> list[dict]:
    # utf-8-sig copes with files saved by Excel or Notepad on Windows
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{k.strip(): (v or "").strip() for k, v in row.items() if k}
                for row in csv.DictReader(f)]


# COMMAND ----------

if "dbutils" in globals():
    import mlflow

    files = {r["doc_id"]: r["path"].split("/")[-1]
             for r in spark.table(f"{SCHEMA}.bronze_documents").select("doc_id", "path").collect()}
    found = [{**r.asDict(), "file_name": files[r["doc_id"]]}
             for r in spark.table(f"{SCHEMA}.gold_recommendations").collect()]
    labels = read_csv(LABELS)
    results = score(labels, found)

    # Title and year can be checked against your manifest for every PDF.
    truth = {m["file_name"]: m for m in read_csv(MANIFEST)}
    guides = [{**r.asDict(), "file_name": files[r["doc_id"]]}
              for r in spark.table(f"{SCHEMA}.gold_guidelines").collect()]
    checked = [g for g in guides if g["file_name"] in truth]
    if checked:
        results["year_accuracy"] = sum(
            str(g["publication_year"]) == truth[g["file_name"]]["year"] for g in checked) / len(checked)
        results["title_accuracy"] = sum(
            similar(g["title"], truth[g["file_name"]]["title"]) >= SAME for g in checked) / len(checked)

    last = spark.sql(f"""SELECT model, prompt_version FROM {SCHEMA}.silver_extraction_raw
                         ORDER BY extracted_at DESC LIMIT 1""").collect()[0]
    user = spark.sql("SELECT current_user()").collect()[0][0]
    mlflow.set_experiment(f"/Users/{user}/docs-ai-extraction")
    with mlflow.start_run(run_name=f"{last['model']}_{last['prompt_version']}_scorer{SCORER_VERSION}"):
        mlflow.log_params({"model": last["model"], "prompt_version": last["prompt_version"],
                           "scorer_version": SCORER_VERSION})
        mlflow.log_metrics({k: float(v) for k, v in results.items()})

    for name, value in results.items():
        print(f"{name}: {value if isinstance(value, int) else format(value, '.0%')}")

    pairs = match(labels, found)
    hit = {id(l) for l, _ in pairs}
    used = {id(f) for _, f in pairs}
    names = {l["file_name"] for l in labels}
    print("\nMATCHED. Read these: each pair should be the same recommendation.")
    for l, f in pairs:
        print(" - LABEL:", l["text"][:150])
        print("   AI   :", f"p. {f['page']}", "|", f["text"][:150])
    print("\nMISSED by the AI:")
    for l in labels:
        if id(l) not in hit:
            print(" -", l["file_name"], "|", l["text"][:150])
    print("\nEXTRA, not in your labels:")
    for f in found:
        if f["file_name"] in names and id(f) not in used:
            print(" -", f["file_name"], "p.", f["page"], "|", f["text"][:150])
