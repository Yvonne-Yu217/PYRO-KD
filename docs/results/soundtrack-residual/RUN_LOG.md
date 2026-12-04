# Soundtrack-residual experiments: run log

Plan: proposal tab "Soundtrack-Residual Selection Plan (Rishabh)". Branch `rishabh/soundtrack-residual`.
Cluster: NYU HPC Cloud Bursting via the `nyu-burst-ood` agent skill (developing), account
`csci_ga_2271-2026fa`, everything under `/scratch/rj3089/pyro-sr`. Teammates' directories are read only.

## Environment notes

- 2026-12-05: the Burst CLI's terminal WebSocket failed with `CERTIFICATE_VERIFY_FAILED` on a python.org
  macOS Python (no system CA store). Fixed locally, without disabling verification, by exporting
  `SSL_CERT_FILE` to certifi's bundle before running the CLI.
- 2026-12-05: `/scratch/yy5919/pyro-kd-derived` (datasets, caches, P1 exemplars) and Yvonne's Hugging Face
  cache are mode 700; `/scratch/yy5919/pyro-resume-results` (earlier outputs) is world-readable.
- `n2c48m24` nodes offer ~24 GB; a 32G request is rejected.

## Jobs

| Date | Job | Partition | Commit | What | Outcome |
|---|---|---|---|---|---|
| 2026-12-05 | 56221 | interactive | - | CPU Jupyter command channel for the CLI (2 h) | running |
| 2026-12-05 | - | n2c48m24 | 4d8dc20 | setup, first submission | rejected at submit: memory 32G not satisfiable |
| 2026-12-05 | 56228 | n2c48m24 | bf0f42a | env overlay, Qwen2.5-VL-7B @cc59489, concept bank, tests | FAILED 1:0 after Miniforge install: `conda install` targeted the inherited Jupyter env `/share/apps/pyenv/py3.9` (EnvironmentNotWritableError). Fix: clear inherited CONDA_*/PYTHON* vars in the job. |
