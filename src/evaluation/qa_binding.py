"""Tie a scored text-evidence QA report to the exact inputs its predictions used.

Chain: QA input file -> (input_sha256) prediction provenance -> (run_fingerprint)
predictions -> (run_fingerprint) evaluation. A report from another condition breaks
a link even when it covers the same question ids.
"""
from src.generation.provenance import check_provenance


def check_binding(name, evaluation, input_report, provenance):
    """Raise unless `evaluation` scored predictions made from `input_report`'s QA inputs."""
    check_provenance(provenance)
    if provenance['input_sha256'] != input_report['output_sha256']:
        raise ValueError(f'{name}: predictions were not made from these QA inputs')
    if not evaluation.get('run_fingerprint') or evaluation['run_fingerprint'] != provenance['run_fingerprint']:
        raise ValueError(f'{name}: evaluation does not score these predictions')
    if evaluation.get('evidence', 'frames') != input_report['evidence']:
        raise ValueError(f'{name}: evaluation and QA inputs use different evidence')
    if name != input_report['condition']:
        raise ValueError(f"condition {name!r} is labelled {input_report['condition']!r} by its QA inputs")
    if input_report['questions_expected'] != evaluation['expected']:
        raise ValueError(f'{name}: evaluation and QA inputs cover different questions')


def check_reports(reports, bindings):
    """reports: [(name, evaluation)]; bindings: {name: (input_report, provenance)}.

    Every text-evidence report must be bound. When the frame baseline of a caption
    condition is present, it must be the run whose frames the captions were checked against.
    """
    evaluations = dict(reports)
    if set(bindings) - set(evaluations):
        raise ValueError(f'bindings without a report: {sorted(set(bindings) - set(evaluations))}')
    for name, evaluation in reports:
        if name in bindings:
            check_binding(name, evaluation, *bindings[name])
            report = bindings[name][0]
            baseline = evaluations.get(report.get('frame_condition'))
            if baseline is not None and baseline.get('run_fingerprint') != report['frame_run_fingerprint']:
                raise ValueError(f"{name}: report {report['frame_condition']!r} is not the frame run these captions "
                                 'were checked against')
        elif evaluation.get('evidence', 'frames') != 'frames':
            raise ValueError(f'{name}: text-evidence reports must be bound to their QA inputs')
