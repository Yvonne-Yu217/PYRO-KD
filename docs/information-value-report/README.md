# Added information-value experiment report

This English LaTeX report develops the December 3 added experiment separately
from the historical report in `docs/report`. It includes the course Agent Log
appendix, completed development evidence, exact data roles and completed exploratory
REFRAMED, EgoSchema and Video-MME evaluations. Authorship details are deferred at the user's request;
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

The December 4 checkpoint has seven pages, including references and the Agent
Log. It contains the completed thirty-clip REFRAMED and 490-question EgoSchema
evaluations; Video-MME remains explicitly pending. Every page was rendered and visually checked. The
readable checkpoint is `output/pdf/information-value-report-checkpoint.pdf`.
After the remaining results arrive, refresh the tables and abstract, rebuild
the final PDF, and inspect every page again.


The December 5 follow-up adds an evidence-indexed action probe and a prospective
minimal-schema ablation on the same development windows. Source artifacts live
in `docs/grounded-action-results`; run `python3 scripts/report_grounded_actions.py`
from the repository root after both complete reviews exist. This separately
binds their table to exact inference and review hashes. It does not overwrite
the original evaluation tables or expand failed development methods to test sets.

The current December 5 report is ten pages: research text ends on page 9, references occupy the remainder of page 9, and the Agent Log is page 10. All ten rendered pages were visually inspected. Current PDF/source hashes and completed execution checks are in `docs/grounded-action-results/report-verification.json`. The two new caption representations fail their unchanged development gates, so neither is expanded into a new full selector matrix.


The December 7 checkpoint adds the complete semantic matrix and completed
occurrence development matrix. It is ten pages: research text and references
through page nine, Agent Log on page ten. All final rendered pages were checked;
no overfull boxes or undefined references remain. The occurrence full evaluation
is explicitly pending. See `../occurrence-results/report-checkpoint.pdf` and its
`checkpoint-report-verification.json`. Run `python3 scripts/refresh_occurrence_report.py`
from the repository root to generate the new full table only when all three
verified reports exist; missing datasets produce a pending statement, never zeros.
