-- create the bronze table
CREATE TABLE IF NOT EXISTS workspace.docs_ai.bronze_documents (
  doc_id STRING, path STRING, content BINARY, ingested_at TIMESTAMP);


-- insert the idempotent records into the bronze table
-- the combination of sha2 256 and qualify function makes the table idempotent
MERGE INTO workspace.docs_ai.bronze_documents t
USING (
  SELECT sha2(content, 256) AS doc_id, path, content,
         current_timestamp() AS ingested_at
  FROM READ_FILES('/Volumes/workspace/docs_ai/raw_pdfs/', format => 'binaryFile')
  QUALIFY row_number() OVER (PARTITION BY sha2(content, 256) ORDER BY path) = 1
) s
ON t.doc_id = s.doc_id
WHEN NOT MATCHED THEN INSERT *;


-- validate that whats on the silver elements also exists on the bronze document
-- SELECT b.path,
--        count(e.element_pos) AS elements,
--        max(e.pdf_page) AS last_page
-- FROM workspace.docs_ai.bronze_documents b
-- LEFT JOIN workspace.docs_ai.silver_elements e ON b.doc_id = e.doc_id
-- GROUP BY b.path;


-- -- further validation for a particular document 
-- -- check to see that the content in the document corresponds with what we have on the table
-- SELECT e.pdf_page, e.element_type, e.content
-- FROM workspace.docs_ai.silver_elements e
-- JOIN workspace.docs_ai.bronze_documents b ON b.doc_id = e.doc_id
-- WHERE b.path LIKE '%pph_bundle%' AND e.pdf_page BETWEEN 8 AND 12
-- ORDER BY e.element_pos;