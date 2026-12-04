# Added information-value experiment report

This English LaTeX report develops the December 3 added experiment separately
from the historical report in `docs/report`. It includes the course Agent Log
appendix, completed development evidence, exact data roles and explicitly
pending frozen evaluations. Authorship details are deferred at the user's request;
the report focuses on results and reproducible evidence.

Regenerate tables from the canonical aggregate artifacts, then compile:

```bash
python3 docs/information-value-report/refresh_tables.py
cd docs/information-value-report
latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
```

`table-provenance.json` lists every table source hash and any evaluation still
pending. Missing results are never rendered as zero. The test aggregate is
created by `scripts/summarize_information_evaluation.py`, which binds final
caption scores to actual final prediction bytes and checks all frozen video
denominators and TTS counts. QA reports are produced by the paired reporters
and retain their prediction/input hashes.

The first compiled draft has five main-text pages, one reference page and one
Agent Log page. Full-run results will replace pending entries. The final PDF
must be rebuilt, rendered and visually inspected after those updates; this
draft is not a completed held-out report.
