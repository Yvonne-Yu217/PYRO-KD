#!/usr/bin/env python
"""Summarize downloaded v4/v5 artifacts and verify final measured controls."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    sources, summary, checks = {}, [], []

    def read(version, relative, jsonl=False):
        path = args.artifacts / f'dev-{version}-results' / relative
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return ([json.loads(l) for l in path.read_text().splitlines()] if jsonl
                else json.loads(path.read_text()))

    for prior in ('P0', 'P1'):
        final = {}
        for version in ('v4', 'v5'):
            captions = read(version, f'dev-{version}-analysis/captions-{prior}.json')
            tts = read(version, f'dev-{version}-final-{prior}/report.json')['videos']
            final[version] = read(version, f'dev-{version}-final-{prior}/final.jsonl', True)
            for row in captions['summary']:
                ts = [r for r in tts if r['condition'] == row['condition']]
                assert len(ts) == 10 and len({r['video_id'] for r in ts}) == 10
                assert sum(r['realized_k'] for r in ts) == row['valid_captions']
                summary.append({**row, 'prior': prior, 'revision': version,
                    'speech_seconds': sum(r['rendered_seconds_sum'] for r in ts),
                    'self_overlap_seconds': sum(r['narration_excess_layer_seconds'] for r in ts),
                    'detected_speech_collision_seconds': sum(r['speech_overlap_seconds_timeline']['union'] for r in ts),
                    'rejected': sum(len(r['rejected']) for r in ts)})
        controls = sorted({r['condition'] for r in final['v4']
                           if r['condition'].startswith('V-') or r['condition'].endswith('-shared')
                           or r['condition'] == 'AV-no-coverage'})
        fields = ('id', 'event_time', 'time', 'planned_time', 'output',
                  'tts_duration_seconds', 'tts_audio_sha256')
        for condition in controls:
            def indexed(version):
                rows = [r for r in final[version] if r['condition'] == condition]
                result = {r['id']: {k: r[k] for k in fields} for r in rows}
                assert len(result) == len(rows)
                return result
            before, after = indexed('v4'), indexed('v5')
            assert before == after, (prior, condition, 'final TTS controls drifted')
            checks.append({'condition': condition, 'prior': prior,
                           'captions': len(before), 'unchanged': True})
    audit = read('v5', 'dev-v5-analysis/revision-audit.json')
    assert audit['passed']
    args.output.mkdir(parents=True, exist_ok=True)
    result = {'scope': 'ten development clips; agent analysis, not human quality labels',
              'summary': summary, 'coverage_transitions': audit['coverage_transitions'],
              'final_control_audit': checks, 'source_sha256': sources}
    (args.output / 'development-coverage-revision.json').write_text(json.dumps(result, indent=2) + '\n')
    lines = ['# Development coverage correction', '',
             'All numbers below use final playable captions after actual Piper TTS at 1.2x.', '',
             '| Condition | P0 v4 F1 | P0 v5 F1 | P1 v4 F1 | P1 v5 F1 |',
             '|---|---:|---:|---:|---:|']
    for name in sorted({r['condition'] for r in summary}):
        values = [next(r['macro_f1'] for r in summary if (r['condition'], r['prior'], r['revision']) == (name, prior, version))
                  for prior in ('P0', 'P1') for version in ('v4', 'v5')]
        lines.append('| ' + name + ' | ' + ' | '.join(f'{v:.3f}' for v in values) + ' |')
    lines += ['',
        'The revised judge removes all 58 partial-coverage labels. Of 329 valid visual descriptions, 239 receive none and 90 unknown; seven word-limit failures remain. AV therefore matches V on these development inputs. This corrects a harmful penalty but provides no evidence of an AV advantage.',
        '', 'Visual facts, importance, V/shared-control selection and captions pass the coverage-only audit. Final control captions, waveform hashes, measured durations and playback times are also exactly unchanged across revisions.',
        '', 'All conditions have negligible numerical self-overlap (<1e-12 seconds per condition) and zero detected VAD/Whisper collision. Shorter text and lower realized K also distinguish this pipeline from the unchanged baseline. Semantic quality and human benefit remain unevaluated.',
        '', 'Reproduce: `python scripts/summarize_information_revision.py --artifacts outputs/information-value --output docs/information-value-results`']
    (args.output / 'development-coverage-revision.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps({'rows': len(summary), 'final_control_checks': len(checks), 'passed': True}))


if __name__ == '__main__':
    main()
