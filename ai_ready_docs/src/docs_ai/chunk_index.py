# Databricks notebook source
# MAGIC %pip install -q "databricks-ai-search>=0.85"

# COMMAND ----------

if "dbutils" in globals():
    dbutils.library.restartPython()

# COMMAND ----------

"""Phase 3, part 1: cut the guidelines into chunks and make them searchable.

Flow
  silver_elements + manifest.csv -> gold_chunks   one row per passage
  gold_chunks                    -> chunks_index  searchable by meaning and keyword
"""
import csv
import hashlib
import html
import re

SCHEMA = "workspace.docs_ai"
MANIFEST = "/Volumes/workspace/docs_ai/labels/manifest.csv"
ENDPOINT = "docs-ai"

# Pages that reprint advice from OLDER guidelines: (part of file name, first, last).
# Keep this the same as EXCLUDE_PAGES in extract.py.
EXCLUDE_PAGES = [("tb_prevention_2020", 50, 54)]

# Sizes in characters. About 4 characters make one token, so 2000 is about 500 tokens.
TARGET, MIN_SIZE, MAX_TABLE, OVERLAP = 2000, 500, 6000, 300

SKIP_SECTIONS = re.compile(
    r"^(references|bibliography|contents|table of contents|acknowledg|abbreviations)", re.I)
CONTENTS_LINE = re.compile(r"\.{5,}|(\. ){5,}")     # "Introduction ........ 7"

# COMMAND ----------

# ---------- Cutting text into chunks ----------


def table_lines(content: str) -> list[str]:
    """Turn table HTML into one 'cell | cell' line per row."""
    rows = re.findall(r"<tr>(.*?)</tr>", content, re.S)
    lines = [" | ".join(html.unescape(re.sub(r"<[^>]+>", " ", c)).strip()
                        for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S))
             for r in rows]
    return [ln for ln in lines if ln.strip(" |")]


def split_table(content: str) -> list[str]:
    """Keep a table whole. If it is huge, split by rows and repeat the header row."""
    lines = table_lines(content)
    if not lines:
        return []
    parts, current = [], [lines[0]]
    for line in lines[1:]:
        if len(current) > 1 and sum(map(len, current)) + len(line) > MAX_TABLE:
            parts.append("\n".join(current))
            current = [lines[0]]
        current.append(line)
    parts.append("\n".join(current))
    return parts


def split_text(text: str) -> list[str]:
    """Split a very long paragraph at sentence ends."""
    if len(text) <= TARGET:
        return [text]
    parts, current = [], ""
    for sentence in re.split(r"(?<=[.!?;])\s+", text):
        if current and len(current) + len(sentence) > TARGET:
            parts.append(current)
            current = ""
        current = f"{current} {sentence}".strip()
    return parts + ([current] if current else [])


def page_is_excluded(file_name: str, page: int) -> bool:
    return any(name in file_name and first <= page <= last
               for name, first, last in EXCLUDE_PAGES)


def chunk_document(elements: list[dict], file_name: str, info: dict) -> list[dict]:
    """Turn one document's elements, in reading order, into chunks."""
    chunks, parts, pages = [], [], []
    section, chunk_section, skipping = "", "", False
    new_text = False      # False while a chunk holds only repeated overlap

    def flush(keep_overlap=False):
        nonlocal parts, pages, new_text, chunk_section
        if parts and new_text:
            text = "\n".join(parts)
            n = len(chunks)
            chunks.append({
                "chunk_id": hashlib.sha256(
                    f"{elements[0]['doc_id']}|{n}|{text}".encode()).hexdigest()[:32],
                "doc_id": elements[0]["doc_id"], "file_name": file_name,
                "title": info["title"], "topic": info["topic"], "year": info["year"],
                "section": chunk_section, "page_start": min(pages), "page_end": max(pages),
                "chunk_text": text,
                "chunk_to_embed": f"{info['title']} ({info['year']})\n{chunk_section}\n{text}",
            })
        # Repeat the last short paragraph, so an idea that crosses the cut is not lost.
        if keep_overlap and parts and len(parts[-1]) <= OVERLAP:
            parts, pages = [parts[-1]], [pages[-1]]
            chunk_section = section
        else:
            parts, pages = [], []
        new_text = False

    def add(text, page):
        nonlocal chunk_section, new_text
        if not parts:
            chunk_section = section
        parts.append(text)
        pages.append(page)
        new_text = True

    for el in elements:
        kind, text, page = el["element_type"], el["content"], el["pdf_page"]
        if kind in ("page_header", "page_footer", "page_number"):
            continue
        if page_is_excluded(file_name, page):
            flush()
            section = ""
            continue
        if kind == "section_header":
            skipping = bool(SKIP_SECTIONS.match(text))
            if sum(map(len, parts)) >= MIN_SIZE or skipping:
                flush()
            section = text[:200]
            if not skipping:
                add(text, page)
            continue
        if skipping or CONTENTS_LINE.search(text):
            continue
        if kind == "table":
            for piece in split_table(text):
                if sum(map(len, parts)) + len(piece) > TARGET:
                    # Keep a short lead-in, such as the caption, with its table.
                    if sum(map(len, parts)) > OVERLAP:
                        flush(keep_overlap=True)
                add(piece, page)
                if len(piece) > TARGET:
                    flush()
            continue
        for piece in split_text(text):
            if parts and sum(map(len, parts)) + len(piece) > TARGET:
                flush(keep_overlap=True)
            add(piece, page)
    flush()
    return chunks


# COMMAND ----------

# ---------- Running it in Databricks ----------

CHUNK_COLS = ("chunk_id STRING, doc_id STRING, file_name STRING, title STRING, topic STRING, "
              "year INT, section STRING, page_start INT, page_end INT, chunk_text STRING, "
              "chunk_to_embed STRING")


def read_manifest(path: str) -> dict:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [{(k or "").strip(): (v or "").strip() for k, v in r.items() if k}
                for r in csv.DictReader(f)]
    return {r["file_name"]: {"title": r["title"], "topic": r["topic"], "year": int(r["year"])}
            for r in rows if r.get("file_name")}


def build_chunks(elements: list[dict], files: dict, manifest: dict) -> list[dict]:
    by_doc = {}
    for el in elements:
        by_doc.setdefault(el["doc_id"], []).append(el)
    chunks = []
    for doc_id, els in by_doc.items():
        name = files[doc_id]
        if name not in manifest:
            raise ValueError(f"{name} is missing from manifest.csv. Add it, upload it, rerun.")
        made = chunk_document(sorted(els, key=lambda e: e["element_pos"]), name, manifest[name])
        if not made:
            raise ValueError(f"No chunks were made for {name}.")
        chunks += made
        print(f"{name}: {len(made)} chunks")
    return chunks


def save_chunks(spark, chunks: list[dict]):
    """MERGE changes only what is different, so only new chunks are embedded again."""
    spark.sql(f"""CREATE TABLE IF NOT EXISTS {SCHEMA}.gold_chunks ({CHUNK_COLS})
                  TBLPROPERTIES (delta.enableChangeDataFeed = true)""")
    spark.createDataFrame(chunks, CHUNK_COLS).createOrReplaceTempView("new_chunks")
    spark.sql(f"""
        MERGE INTO {SCHEMA}.gold_chunks t USING new_chunks s ON t.chunk_id = s.chunk_id
        WHEN MATCHED AND t.chunk_to_embed <> s.chunk_to_embed THEN UPDATE SET *
        WHEN NOT MATCHED THEN INSERT *
        WHEN NOT MATCHED BY SOURCE THEN DELETE""")


def update_index(client, embedding_model: str):
    """Create the endpoint and index the first time. Afterwards, just sync."""
    existing = client.list_endpoints().get("endpoints", [])
    endpoint = existing[0]["name"] if existing else ENDPOINT   # Free Edition allows one
    if not existing:
        print("Creating the search endpoint. This can take several minutes.")
        client.create_endpoint(name=endpoint, endpoint_type="STANDARD")
    client.wait_for_endpoint(endpoint, verbose=True)

    index_name = f"{SCHEMA}.chunks_index"
    if client.index_exists(endpoint_name=endpoint, index_name=index_name):
        index = client.get_index(index_name=index_name)
        index.sync()
    else:
        print("Creating the index. This can take several minutes.")
        index = client.create_delta_sync_index(
            endpoint_name=endpoint, index_name=index_name,
            source_table_name=f"{SCHEMA}.gold_chunks", pipeline_type="TRIGGERED",
            primary_key="chunk_id", embedding_source_column="chunk_to_embed",
            embedding_model_endpoint_name=embedding_model)
    index.wait_until_ready(verbose=True, wait_for_updates=True)
    return index


def main(spark, client, embedding_model: str):
    files = {r["doc_id"]: r["path"].split("/")[-1] for r in spark.sql(
        f"SELECT doc_id, path FROM {SCHEMA}.bronze_documents").collect()}
    elements = [r.asDict() for r in spark.sql(
        f"""SELECT doc_id, element_pos, element_type, content, pdf_page
            FROM {SCHEMA}.silver_elements""").collect()]
    chunks = build_chunks(elements, files, read_manifest(MANIFEST))
    save_chunks(spark, chunks)
    print(f"gold_chunks: {len(chunks)} rows")
    index = update_index(client, embedding_model)
    rows = index.describe().get("status", {}).get("indexed_row_count")
    print(f"Index ready. Rows in the index: {rows}")


if "dbutils" in globals():
    from databricks.ai_search.client import AISearchClient

    dbutils.widgets.text("embedding_model", "databricks-qwen3-embedding-0-6b", "Embedding model")
    main(spark, AISearchClient(disable_notice=True),
         dbutils.widgets.get("embedding_model").strip())
