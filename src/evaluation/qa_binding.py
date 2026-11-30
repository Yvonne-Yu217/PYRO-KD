"""Tie a scored text-evidence QA report to the exact inputs its predictions used.

Chain: QA input file -> (input_sha256) prediction provenance -> (run_fingerprint)
predictions -> (run_fingerprint) evaluation. A report from another condition breaks
a link even when it covers the same question ids. A retry keeps the run fingerprint
but changes the prediction file, so the evaluation must also have scored the file's
current bytes (its `input_sha256`).
"""
import hashlib
import json
from pathlib import Path

from src.generation.provenance import check_provenance


def provenance_path(predictions):
    predictions = Path(predictions)
    return predictions.with_suffix(predictions.suffix + '.provenance.json')


def load_binding(input_report, predictions):
    """(QA input report, prediction provenance, SHA-256 of the current prediction file)."""
    return (json.loads(Path(input_report).read_text(encoding='utf-8')),
            json.loads(provenance_path(predictions).read_text(encoding='utf-8')),
            hashlib.sha256(Path(predictions).read_bytes()).hexdigest())


def check_binding(name, evaluation, input_report, provenance, predictions_sha256):
    """Raise unless `evaluation` scored predictions made from `input_report`'s QA inputs."""
    check_provenance(provenance)
    if provenance['input_sha256'] != input_report['output_sha256']:
        raise ValueError(f'{name}: predictions were not made from these QA inputs')
    if not evaluation.get('run_fingerprint') or evaluation['run_fingerprint'] != provenance['run_fingerprint']:
        raise ValueError(f'{name}: evaluation does not score these predictions')
    if evaluation.get('input_sha256') != predictions_sha256:
        raise ValueError(f'{name}: predictions changed since this evaluation; score the current file')
    if evaluation.get('evidence', 'frames') != input_report['evidence']:
        raise ValueError(f'{name}: evaluation and QA inputs use different evidence')
    if name != input_report['condition']:
        raise ValueError(f"condition {name!r} is labelled {input_report['condition']!r} by its QA inputs")
    if input_report['questions_expected'] != evaluation['expected']:
        raise ValueError(f'{name}: evaluation and QA inputs cover different questions')


def check_reports(reports, bindings):
    """reports: [(name, evaluation)]; bindings: {name: load_binding(...)}.

    Every text-evidence report must be bound. When the frame baseline of a caption
    condition is present, it must be the run whose frames the captions were checked against, scored on the
    prediction file that run had when the caption QA inputs were built.
    """
    evaluations = dict(reports)
    if set(bindings) - set(evaluations):
        raise ValueError(f'bindings without a report: {sorted(set(bindings) - set(evaluations))}')
    for name, evaluation in reports:
        if name in bindings:
            check_binding(name, evaluation, *bindings[name])
            report = bindings[name][0]
            baseline = evaluations.get(report.get('frame_condition'))
            if baseline is not None and baseline.get('input_sha256') != report['frame_predictions_sha256']:
                raise ValueError(f"{name}: report {report['frame_condition']!r} scores other frame predictions than "
                                 'the ones recorded with these captions')
            if baseline is not None and baseline.get('run_fingerprint') != report['frame_run_fingerprint']:
                raise ValueError(f"{name}: report {report['frame_condition']!r} is not the frame run these captions "
                                 'were checked against')
        elif evaluation.get('evidence', 'frames') != 'frames':
            raise ValueError(f'{name}: text-evidence reports must be bound to their QA inputs')
