# Databricks notebook source
# MAGIC %pip install pymupdf

# COMMAND ----------

"""Parse PDFs into one row per heading, paragraph or table.

Uses PyMuPDF, so it needs no AI model. It reads the text stored inside each
PDF and works out what each piece is from its font size and its position.
"""
import hashlib
import html
import re
from collections import Counter

import pymupdf

VOLUME = "/Volumes/workspace/docs_ai/raw_pdfs"
BRONZE = "workspace.docs_ai.bronze_documents"
TARGET = "workspace.docs_ai.silver_elements"
MAX_FILES_PER_RUN = 5


def clean(text: str) -> str:
    # Some WHO fonts store the "at least" sign as a micro sign. A micro sign never
    # comes before a number in normal text, so this swap is safe.
    text = re.sub(r"[\u00b5\u03bc]\s*(?=\d)", "\u2265 ", text)
    return re.sub(r"\s+", " ", text).strip()


def join_lines(lines: list[str]) -> str:
    """Join wrapped lines. A line ending in a hyphen joins without a space."""
    out = ""
    for line in lines:
        out += line if (not out or out.endswith("-")) else " " + line
    return clean(out)


def body_font_size(doc) -> float:
    """The font size used by most characters is the size of normal text."""
    sizes = Counter()
    for page in doc:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                for span in line["spans"]:
                    sizes[round(span["size"], 1)] += len(span["text"].strip())
    return sizes.most_common(1)[0][0] if sizes else 10.0


def is_heading(line: dict, body: float) -> bool:
    """Headings are larger than normal text, or short and fully bold."""
    spans = [s for s in line["spans"] if s["text"].strip()]
    text = clean("".join(s["text"] for s in spans))
    if not spans or not re.search(r"[A-Za-z]{2}", text):
        return False
    if min(s["size"] for s in spans) >= body * 1.15:
        return True
    all_bold = all(s["flags"] & 16 or "bold" in s["font"].lower() for s in spans)
    return all_bold and len(text) <= 120 and not text.endswith((".", ",", ";"))


def margin_key(text: str) -> str:
    """Page numbers change on every page, so ignore digits when comparing."""
    return re.sub(r"\d+", "#", text.lower())


def repeated_margin_text(doc) -> set[str]:
    """Text near the top or bottom edge that repeats is a running header."""
    seen = Counter()
    for page in doc:
        height = page.rect.height
        keys = {
            margin_key(clean(b[4]))
            for b in page.get_text("blocks")
            if b[6] == 0 and (b[3] < height * 0.09 or b[1] > height * 0.91)
        }
        seen.update(keys)
    return {key for key, count in seen.items() if count >= 3}


def table_html(rows: list[list]) -> str:
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(clean(c or ''))}</td>" for c in row) + "</tr>"
        for row in rows
    )
    return f"<table>{body}</table>"


def real_tables(page) -> list:
    """Keep tables with at least 2 rows and 2 columns that are mostly filled."""
    keep = []
    for table in page.find_tables().tables:
        rows = table.extract()
        cells = [c for row in rows for c in row]
        filled = sum(1 for c in cells if c and c.strip())
        if len(rows) >= 2 and table.col_count >= 2 and filled >= len(cells) * 0.5:
            keep.append((pymupdf.Rect(table.bbox), table_html(rows)))
    return keep


def parse_pdf(content: bytes) -> list[dict]:
    doc = pymupdf.open(stream=content, filetype="pdf")
    doc_id = hashlib.sha256(content).hexdigest()  # same ID as bronze_documents
    body = body_font_size(doc)
    margins = repeated_margin_text(doc)
    rows = []

    def add(kind: str, text: str, page_id: int):
        if text:
            rows.append({
                "doc_id": doc_id, "element_pos": len(rows), "element_type": kind,
                "content": text, "page_id": page_id, "pdf_page": page_id + 1,
            })

    for page_id, page in enumerate(doc):
        height = page.rect.height
        tables = real_tables(page)
        written = set()
        for block in page.get_text("dict")["blocks"]:
            if block["type"] != 0:
                continue
            box = pymupdf.Rect(block["bbox"])
            centre = pymupdf.Point((box.x0 + box.x1) / 2, (box.y0 + box.y1) / 2)

            inside = next((i for i, (r, _) in enumerate(tables) if centre in r), None)
            if inside is not None:
                if inside not in written:
                    add("table", tables[inside][1], page_id)
                    written.add(inside)
                continue

            lines = [(ln, clean("".join(s["text"] for s in ln["spans"])))
                     for ln in block["lines"]]
            lines = [(ln, text) for ln, text in lines if text]
            whole = clean(" ".join(text for _, text in lines))
            at_top, at_bottom = box.y1 < height * 0.09, box.y0 > height * 0.91
            if at_top or at_bottom:
                if re.fullmatch(r"[\divxlc]+", whole.lower()):
                    add("page_number", whole, page_id)
                    continue
                if margin_key(whole) in margins:
                    add("page_header" if at_top else "page_footer", whole, page_id)
                    continue

            # Split a block when it switches between heading and normal text.
            group, group_is_heading = [], None
            for line, text in lines:
                heading = is_heading(line, body)
                if group and heading != group_is_heading:
                    add("section_header" if group_is_heading else "text",
                        join_lines(group), page_id)
                    group = []
                group.append(text)
                group_is_heading = heading
            if group:
                add("section_header" if group_is_heading else "text",
                    join_lines(group), page_id)

        for i, (_, table) in enumerate(tables):
            if i not in written:
                add("table", table, page_id)
    return rows


# COMMAND ----------

# This part runs only inside Databricks, where `spark` already exists.
if "spark" in globals():
    spark.sql(f"""
        CREATE TABLE IF NOT EXISTS {TARGET} (
          doc_id STRING, element_pos INT, element_type STRING, content STRING,
          page_id INT, pdf_page INT)""")

    # Only files that have not been parsed yet.
    todo = spark.sql(f"""
        SELECT b.doc_id, b.path FROM {BRONZE} b
        LEFT ANTI JOIN {TARGET} e ON b.doc_id = e.doc_id
        ORDER BY b.path LIMIT {MAX_FILES_PER_RUN}""").collect()

    for item in todo:
        path = item["path"].replace("dbfs:", "", 1)
        with open(path, "rb") as f:
            elements = parse_pdf(f.read())
        if not elements:
            print(f"NO TEXT FOUND: {path} (it may be a scanned PDF)")
            continue
        spark.createDataFrame(
            elements,
            "doc_id STRING, element_pos INT, element_type STRING, content STRING, "
            "page_id INT, pdf_page INT",
        ).write.mode("append").saveAsTable(TARGET)
        print(f"{path}: {len(elements)} elements, last page {elements[-1]['pdf_page']}")

    print(f"Done. Parsed {len(todo)} new file(s).")
