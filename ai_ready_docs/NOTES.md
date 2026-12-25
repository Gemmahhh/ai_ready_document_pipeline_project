Phase 2 finished with prompt v2.

Scores on 21 labelled recommendations from 2 PDFs:
  v1: precision 22%, recall 95% (old scorer, exact labels)
  v2: precision 67%, recall 86% (scorer 2)
Model: databricks-meta-llama-3-3-70b-instruct

Known limits:
- Misses about 1 in 7 recommendations
- About 1 in 3 rows is not a formal recommendation
- Strength is right 72% of the time, certainty 67%
- The prompt was tuned on the same 2 PDFs used for scoring

Optional later:
- Run the "where was it lost" cell and try one last v3
- Label one new PDF for a fair final score