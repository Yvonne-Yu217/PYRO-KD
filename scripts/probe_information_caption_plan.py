#!/usr/bin/env python
"""Four development cases: retain selected content while rechecking its images.

This probe changes generation only. It reads no reference captions or answers
and leaves the completed coverage-only revision untouched.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_information_value import get_backend, request, read
from src.generation.prompts import build_prompt


def candidate_plan_prompt(row):
    prompt = build_prompt('P0', row['event_time'], 4, 2., 9,
                          audio_timeline_text='Nearby audio evidence: ' +
                          json.dumps(row['audio_evidence'], ensure_ascii=False))
    return prompt + (
        '\nAn earlier visual pass selected this moment using the tentative description below. '
        'Check it against the images. Preserve the main visible action or state when supported; '
        'correct or omit unsupported details. Prioritize that action over incidental background. '
        'Do not treat this tentative description as verified truth. '
        'Return only one audio-description sentence of at most nine words.\n'
        'Tentative visual description: ' + json.dumps([f['text'] for f in row.get('facts', [])]))


def probe_cases(rows):
    eligible = [r for r in rows if r['condition'] == 'V-flat' and r['prior'] == 'P0']
    videos = sorted({r['video_id'] for r in eligible})[:4]
    if len(videos) != 4:
        raise ValueError('four development videos required')
    return [min((r for r in eligible if r['video_id'] == v),
                key=lambda r: (r['event_time'], r['id'])) for v in videos]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    prepared = read(args.root / 'prepared.json')
    if prepared['config']['dataset']['subset'] != 'dev' or len(prepared['videos']) != 10:
        raise ValueError('probe is restricted to the frozen ten development clips')
    source = args.root / 'generations-P0.jsonl'
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    selected = read(args.root / 'selection.json')
    if len(rows) != sum(r['realized_k'] for r in selected):
        raise ValueError('incomplete parent generation')
    cases = probe_cases(rows)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {'scope': 'four development cases; no reference labels or test tuning',
                'case_policy': 'earliest V-flat event in each of the first four lexicographically sorted videos',
                'case_ids': [r['id'] for r in cases],
                'parent_generation_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()}
    (args.output / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    backend = get_backend(prepared['config'])
    with (args.output / 'comparisons.jsonl').open('x') as handle:
        for row in cases:
            prompt = candidate_plan_prompt(row)
            result = request(backend, args.output, row['id'] + ':plan-probe', prompt,
                             row['frames'], max_tokens=128)
            attempts = [result]
            if not result.get('error') and len(result['text'].split()) > 9:
                result = request(backend, args.output, row['id'] + ':plan-probe:shorten',
                                 prompt + '\nUse at most six words.', row['frames'], max_tokens=96)
                attempts.append(result)
            record = {k: row[k] for k in ('id', 'video_id', 'event_time', 'frames', 'facts')}
            record.update(original_output=row['output'], original_error=row.get('error'),
                          revised_output=result.get('text', ''), attempts=attempts)
            if result.get('error') or not result.get('text', '').strip() or len(result['text'].split()) > 9:
                record['error'] = result.get('error') or 'empty_or_word_budget'
            handle.write(json.dumps(record) + '\n'); handle.flush()
            print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
