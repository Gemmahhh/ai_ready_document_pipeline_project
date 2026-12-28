# Databricks notebook source
# MAGIC %pip install -q "databricks-sdk[openai]" "mlflow[databricks]==3.19.0"

# COMMAND ----------

if "dbutils" in globals():
    dbutils.library.restartPython()

# COMMAND ----------

"""Phase 6, part 3: put the champion online (optional).

  deploy     put the champion behind a web address, then ask it your question
  ask        ask the web address another question
  rollback   make the previous version champion again, and put it online
  delete     remove the web address when you have finished
"""
MODEL = "workspace.docs_ai.guideline_rag"
ENDPOINT = "guideline-rag"

# COMMAND ----------

if "dbutils" in globals():
    import json
    import time

    import mlflow
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import EndpointCoreConfigInput, ServedEntityInput

    dbutils.widgets.dropdown("step", "ask", ["deploy", "ask", "rollback", "delete"], "1. Step")
    dbutils.widgets.text("question", "How should blood loss be measured after a vaginal birth?",
                         "2. Question")
    step, question = dbutils.widgets.get("step"), dbutils.widgets.get("question")
    mlflow.set_registry_uri("databricks-uc")
    client, w = mlflow.MlflowClient(), WorkspaceClient()
    exists = ENDPOINT in [e.name for e in w.serving_endpoints.list()]

    def put_online():
        version = client.get_model_version_by_alias(MODEL, "champion").version
        entity = ServedEntityInput(entity_name=MODEL, entity_version=str(version),
                                   workload_size="Small", scale_to_zero_enabled=True)
        print(f"Putting version {version} online. This often takes 10 minutes or more.")
        if exists:
            w.serving_endpoints.update_config_and_wait(ENDPOINT, served_entities=[entity])
        else:
            w.serving_endpoints.create_and_wait(ENDPOINT, config=EndpointCoreConfigInput(
                name=ENDPOINT, served_entities=[entity]))

    def ask():
        start = time.time()
        reply = w.serving_endpoints.query(ENDPOINT, dataframe_records=[{"question": question}])
        a = reply.predictions[0]
        print(f"\nQUESTION: {question}\n\n{a['response']}\n")
        for s in json.loads(a["sources"]):
            print(f"  [{s['number']}] {s['title']} ({s['year']}), {s['pages']}")
        print(f"\nPrompt {a['prompt_version']}, answered in {time.time() - start:.1f} seconds.")

    if step == "delete":
        if exists:
            w.serving_endpoints.delete(ENDPOINT)
        print("The endpoint is gone. Every version is still in the registry.")
    elif step == "ask":
        if not exists:
            raise ValueError("Nothing is online yet. Set the step to deploy first.")
        ask()
    else:
        if step == "rollback":
            now = client.get_model_version_by_alias(MODEL, "champion").version
            try:
                back = client.get_model_version_by_alias(MODEL, "previous").version
            except mlflow.exceptions.MlflowException:
                raise ValueError("No version has been replaced yet, so there is nothing "
                                 "to go back to.") from None
            client.set_registered_model_alias(MODEL, "champion", back)
            client.set_registered_model_alias(MODEL, "previous", now)
            print(f"Champion changed from version {now} back to version {back}.")
        if step == "deploy" or exists:
            put_online()
            ask()
