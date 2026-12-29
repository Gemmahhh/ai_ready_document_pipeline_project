# AI-ready document pipeline

A Databricks pipeline that turns WHO guideline PDFs into checked tables and cited answers, and measures how good both are.

Upload a PDF and run one job. The pipeline reads it, extracts its recommendations, makes it searchable, and fails on purpose if answer quality drops. An AI assistant can then query the results through a small MCP server.

> This is a portfolio project, not medical advice. Always check the original guideline.

## Results

| What was measured | Result |
| --- | --- |
| Correct answers on the test questions | **20 of 25** |
| Right document found | 24 of 25 |
| Answers supported by the retrieved text | 23 of 25 |
| Questions outside the documents that were declined | 5 of 5 |
| LLM judge agreement with my own grading | 23 of 25 (kappa 0.80) |
| Typical time per answer | 1.2 seconds |

With 25 questions, 20 correct means the true score could plausibly be anywhere from about 61% to 91%. I report counts for that reason.


### Does retrieval help?

The model may already know WHO guidance, so I also tested it without any documents.

| Setup | Correct (of 25) |
| --- | --- |
| No search, model memory only | 8 |
| Vector search, top 5 | 18 |
| Hybrid search, top 5 (used) | 20 |
| Hybrid search, top 10 | 19 |

## How it works

```mermaid
flowchart TD
    PDF[WHO guideline PDFs] --> B[(bronze_documents)]
    B -->|PyMuPDF| S[(silver_elements)]
    S -->|LLM extraction| V{Validation}
    V -->|passes| G[(gold_recommendations)]
    V -->|fails| Q[(quarantine)]
    S -->|chunking| C[(gold_chunks)]
    C --> I[AI Search index]
    I --> R[RAG: cited answers]
    R -->|LLM judge| E[MLflow evaluation]
    E --> K{Quality gate}
    G --> M[MCP server]
    R --> M
    M --> A[AI assistant]
```

| Stage | What happens |
| --- | --- |
| **Ingest and parse** | Files are identified by a hash of their content, so reruns never process one twice. PyMuPDF splits each PDF into headings, paragraphs and tables with page numbers. |
| **Extract and validate** | Llama 3.3 70B fills a fixed schema. Every item must have valid values and a quote that really appears in the PDF. Anything else goes to quarantine with a reason. |
| **Retrieve and answer** | Text is chunked by section and searched by meaning and keyword together. Answers cite the document and page, or say that the documents don't cover the question. |
| **Evaluate** | 30 hand-written test questions are scored by a different model family (gpt-oss-120b). I graded the 25 answerable ones myself to check that judge. |
| **Orchestrate** | A Lakeflow job runs everything. It checks the data first, evaluates only when something has changed, and fails if a score falls more than 2 questions below the baseline. |
| **Version** | The whole RAG system is registered in MLflow with champion and challenger aliases. It was also deployed to a Model Serving endpoint, tested, and then removed. |
| **Serve to AI tools** | An MCP server offers three read-only tools. It uses fixed queries with bound parameters, so an assistant can't run its own SQL. |

## What I learned by measuring

**My first extraction score was wrong because of my labels.** It showed 38% recall. I had shortened the recommendations when labelling them, so correct extractions didn't match. With exact labels, recall was 95%, and the real problem turned out to be 22% precision.

**A stricter prompt traded some recall for far less noise.**

| Extraction prompt | Precision | Recall |
| --- | --- | --- |
| v1 | 22% (20 of 90) | 95% (20 of 21) |
| v2 (used) | 67% (18 of 27) | 86% (18 of 21) |

**Some extractions were real but outdated.** One guideline reprints older WHO recommendations in an annex. Those pages are now excluded from extraction and search, and a unit test keeps it that way.

**One symbol changed the meaning.** A PDF font turned "≥ 12 months" into "µ 12 months". The parser now repairs it, and a data check fails the job if it comes back.

**A better-looking prompt was not promoted.** Answer prompt v2 scored 21 of 25 against 20 for v1. I had set a minimum lead of 3 before testing, because 1 or 2 could be luck, so v1 stayed.

## Known limits

- The collection is small, so results may not carry over to a larger one.
- About 1 in 3 extracted rows is not a formal recommendation, and about 1 in 7 real ones is missed.
- Of the 18 matched recommendations, strength was right for 13 and certainty for 12.
- The extraction prompt was tuned on the same 2 PDFs used to score it, so expect lower scores on new documents.
- It can't count or summarise across a whole document, because it only sees a few passages at a time.
- Scanned PDFs are not supported.

## Tech stack

Databricks (Unity Catalog, Delta Lake, Lakeflow Jobs, AI Search, Model Serving, Declarative Automation Bundles), MLflow 3, PySpark, SQL, Python, PyMuPDF, Pydantic, MCP, pytest and GitHub Actions.

## Run it yourself

You need a Databricks workspace (Free Edition works), the [Databricks CLI](https://docs.databricks.com/aws/en/dev-tools/cli/install) and [uv](https://docs.astral.sh/uv/).

**1. Create the storage.** In the Databricks SQL Editor:

```sql
CREATE SCHEMA IF NOT EXISTS workspace.docs_ai;
CREATE VOLUME IF NOT EXISTS workspace.docs_ai.raw_pdfs;
CREATE VOLUME IF NOT EXISTS workspace.docs_ai.labels;
```

**2. Add the documents.** The PDFs aren't in this repo. Download them from the links in `data/manifest.csv` into a `pdfs` folder, using the file names given there. Then:

```bash
databricks auth login --host https://YOUR-WORKSPACE-ADDRESS
databricks fs cp ./pdfs dbfs:/Volumes/workspace/docs_ai/raw_pdfs -r
databricks fs cp ./data dbfs:/Volumes/workspace/docs_ai/labels -r
```

**3. Deploy and run.** Put your workspace address in `databricks.yml` and your email in `resources/docs_pipeline.job.yml`. Then:

```bash
databricks bundle deploy --target dev
databricks bundle run --target dev docs_pipeline
```

Each run parses up to 5 new PDFs and sends up to 50 extraction requests, to stay within the free quota. Run it again until nothing is waiting.

**4. Run the tests.**

```bash
uvx --python 3.12 --with pymupdf --with pydantic --with mlflow-skinny --with "mcp>=2,<3" pytest unit_tests -q
```

**5. Connect an AI assistant.** Set your Databricks profile name in `.mcp.json`, check the server, then start `claude` in this folder and approve it:

```bash
uv run --script mcp_server/server.py --check
```

Then ask: *"Use the guidelines tools: how should blood loss be measured after birth? Give the page."*

## Data and licence

The guidelines are published by the World Health Organization under [CC BY-NC-SA 3.0 IGO](https://creativecommons.org/licenses/by-nc-sa/3.0/igo/). WHO does not endorse this project. The main documents are:

- [Assessment of postpartum blood loss and use of a treatment bundle for postpartum haemorrhage](https://www.who.int/publications/i/item/9789240085398) (2023)
- [Consolidated guidelines for postpartum haemorrhage](https://www.who.int/publications/i/item/9789240115637) (2025)
- [Tuberculosis, module 1: preventive treatment](https://iris.who.int/handle/10665/331170) (2020)
- [Tuberculosis, module 5: children and adolescents](https://iris.who.int/handle/10665/352522) (2022)
- [Tuberculosis, module 6: comorbidities](https://www.who.int/publications/i/item/9789240111967) (2025)

The full list is in `data/manifest.csv`. PyMuPDF, which reads the PDFs, is available under the AGPL or a commercial licence.