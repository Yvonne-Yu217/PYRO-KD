# PYRO-KD

PYRO-KD studies **when to describe a video**. Given a fixed number of descriptions, we compare uniform sampling, visual cues, audio cues, and their combination against human narration times. Frozen vision-language models then write captions that must fit between lines of dialogue. We also test whether the selected frames help answer video questions.

[Current report draft (PDF)](report/main.pdf) · [LaTeX source](report/main.tex) · [Overleaf sync](docs/REPORT_SYNC.md)

## What the timing sweep found

Starting one second into a dialogue pause improved timing on all three test sets. The combined selector had its largest advantage over audio alone on MTG-AD.

| Test set | Timing F1 difference (AV_v2 − A_cue) |
| --- | ---: |
| MTG-AD (99 videos) | +0.034 |
| REFRAMED Test B (174 clips from held-out training movies) | +0.016 |
| REFRAMED test-v2 (61 official test clips) | 0.000 |

Both selectors used the one-second delay. F1 measures how often selected times match human narration starts within two seconds. The delay leaves less room to speak, so models that write longer captions sometimes exceeded the word limit. Caption quality still needs human evaluation.

[Four-model results and QA](docs/results/av-timing-vlm/TRACKER.md) · [Where the selectors differ](docs/results/av-timing-vlm/analysis/README.md) · [Experiment design](docs/results/av-timing-vlm/MATRIX.md)

## Getting started

Follow the [pipeline guide](docs/PIPELINE_GUIDE.md) for local setup, tests, and experiment commands, or the [HPC guide](hpc/README.md) for Slurm jobs. The [source overview](src/README.md) maps the code to each stage.

The earlier Revision 1.5 study covers REFRAMED audio description, EgoSchema, and Video-MME. Its [paper](docs/report/main.pdf), [slides](docs/slides/main.pdf), [results and limitations](docs/REVISION15_DELIVERY.md), and [reproduction instructions](docs/RESULTS_REPRODUCTION.md) are available separately.
