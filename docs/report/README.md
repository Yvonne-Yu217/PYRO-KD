# Research report for team review

`main.tex` and `main.pdf` contain the completed authorized local experiment
results: development diagnostics, all31selector configurations, the20-cell core
matrix (10local evaluated and10APIdeferred), formal audio-context ablations,
ten long-QA conditions, and three EgoSchema conditions. There are no pending
local-result slots. The English Agent Log appendix summarizes failures and
verification; the chronological log remains `docs/AGENT_LOG.md`.

Human author names, individual contributions, and the original track declaration
still require truthful team confirmation. Paid-model/rubric comparisons, human
detector labels and blinded peer ratings remain deferred. Cue2Narrate is
unavailable. Long A/AV comparisons have unequal realized frame budgets and are
explicitly diagnostics, not equal-budget causal evidence. The report is for team
review, not a claim that every original proposal requirement is complete.

`python docs/report/refresh_tables.py` regenerates all paper/deck tables from
checked-in canonical JSON/CSV sources and records their hashes. It verifies
3398local core attempts,3108valid captions,3024individual speech fits,360valid
long-QA answers and three fixed490-question EgoSchema conditions. Correctness,
confidence intervals and comparisons are taken from canonical exports; no new
inference, human annotation or statistical tuning occurs during typesetting.

Build from the repository root with existing read-only container TeX:

```bash
source hpc/config.sh
in_env ro 'cd docs/report && pdflatex -interaction=nonstopmode -halt-on-error main.tex && pdflatex -interaction=nonstopmode -halt-on-error main.tex'
```

The host lacks TeX; the existing container has `/usr/bin/pdflatex`. No software
installation is needed. Compile intermediates are ignored. `verification.json`
records source/PDF hashes, page counts and layout checks. Before submission,
confirm team attribution, inspect the PDF, rehearse the code walkthrough, and
preserve the documented scope limits and deferred human/API requirements.

Development CV is specifically five folds on ten movies over the eight-point
global NSE/SC/GF grid. Superclass variants are fixed±0.5 ablations; learned
superclass coefficients and VN/OP grid tuning were not completed. The frozen
inference source passed817tests; the later integrated report branch passed847,
with3skips and5974subtests. Tests do not replace scientific or human evidence.

**30 November revision:** `main.tex` was revised (new abstract, bridged speech-cue
note, P1 length diagnostic, human/rubric evaluation status, a "What we learned"
section and review findings in the appendix). Table inputs are unchanged. It has
been recompiled: `main.pdf` and `verification.json` were rebuilt on 1 December with tectonic (see the `note` field), not with the container `pdflatex`.

**4 December revision:** claims were narrowed after checking the text against the
result files (see the agent log). `main.pdf` was rebuilt with tectonic.

**Architecture figure:** `architecture.tex` is the TikZ source of Figure 1 and is
included by `main.tex`. It needs the `tikz` libraries `positioning`, `arrows.meta`,
`fit` and `backgrounds`. Edit it if the pipeline changes. `AV_v2` is not drawn
because it has no evaluated results yet.

**16 December revision:** added a development-only subsection on AV's gap-fit
weight (selection check, 380-description test and a penalized re-tuning that found
no improvement), the 7 to 9 December fixes to the agent log, and an updated test
count. No test result or table input changed. Rebuilt with tectonic. To keep the body within the course's 9 pages excluding references, the new subsection is short, one duplicate paragraph was removed, figures were set to 0.9 of the column width and paragraph spacing was reduced to 2 pt.
