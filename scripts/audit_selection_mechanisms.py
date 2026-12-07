#!/usr/bin/env python3
"""Label-free diagnostics of audio evidence and temporal representation.

Writes one bounded per-video report plus an aggregate. No QA answers or AD
references are loaded. Similarity diagnostics are proxies, not quality scores.
"""
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.run_information_value import GENERIC_AUDIO_LABELS
from scripts.run_semantic_matrix import read, sha, source_facts, verify, write_bound


def evidence_state(candidate):
    audio = candidate.get('audio_evidence', {})
    speech = [s.get('text', '').strip().lower() for s in audio.get('speech', [])]
    events = [s.get('label', '').strip().lower() for s in audio.get('events', [])]
    kept_speech = [s for s in speech if s and s not in GENERIC_AUDIO_LABELS]
    kept_events = [s for s in events if s and s not in GENERIC_AUDIO_LABELS]
    if kept_speech and kept_events:
        return 'speech_and_events'
    if kept_speech:
        return 'speech_only'
    if kept_events:
        return 'events_only'
    return 'generic_or_empty_only' if speech or events else 'no_evidence'


def selection_geometry(candidates, selected, vectors, duration):
    by_id = {c['id']: c for c in candidates}
    chosen = [by_id[c['id']] for c in selected]
    times = np.asarray([c['event_time'] for c in candidates])
    chosen_times = np.asarray([c['event_time'] for c in chosen])
    gaps = np.diff([0, *sorted(chosen_times), duration])
    result = {'selected': len(chosen), 'candidates': len(candidates),
              'largest_unrepresented_interval_seconds': float(gaps.max()),
              'importance_counts': dict(Counter(c['facts'][0]['importance'] for c in chosen))}
    if not chosen or not candidates:
        return {**result, 'mean_global_semantic_coverage': 0.0,
                'mean_occurrence_coverage_60s': 0.0,
                'best_semantic_match_over_60s': 0,
                'mean_nearest_selected_time_seconds': None}
    a = np.asarray([vectors[c['id']] for c in candidates])
    b = np.asarray([vectors[c['id']] for c in chosen])
    sim = np.clip(a @ b.T, 0, 1)
    distance = abs(times[:, None] - chosen_times[None, :])
    # For tied semantic maxima, choose the nearest occurrence, not the first ID.
    tied = np.isclose(sim, sim.max(axis=1, keepdims=True), atol=1e-8, rtol=0)
    best_distance = np.where(tied, distance, np.inf).min(axis=1)
    return {**result, 'mean_global_semantic_coverage': float(sim.max(axis=1).mean()),
            'mean_occurrence_coverage_60s': float((sim * np.exp(-distance / 60)).max(axis=1).mean()),
            'best_semantic_match_over_60s': int((best_distance > 60).sum()),
            'mean_nearest_selected_time_seconds': float(distance.min(axis=1).mean())}


def audit(root, output):
    freeze, data = verify(root)
    facts, _ = source_facts(Path(freeze['source']), data)
    selection = read(root / 'selection.json')
    counts, reports = Counter(), {}
    for video in data['videos']:
        vid = video['video_id']
        cs = [c for c in facts[vid] if not c.get('error') and 0 <= c['event_time'] <= video['duration']]
        states = Counter((evidence_state(c), c['facts'][0].get('coverage', 'unknown')) for c in cs)
        counts.update(states)
        path = root / 'embeddings' / (vid + '.npz')
        meta = read(path.with_suffix('.json'))
        if meta['array_sha256'] != sha(path) or meta['freeze_sha256'] != sha(root / 'input-freeze.json'):
            raise ValueError('unbound embeddings')
        vectors = dict(zip(meta['ids'], np.load(path, allow_pickle=False)['embeddings']))
        by = {r['condition']: r for r in selection if r['video_id'] == vid}
        geometry = {name: selection_geometry(cs, r['selected'], vectors, video['duration'])
                    for name, r in by.items() if r.get('objective') is not None}
        same = {}
        for name in geometry:
            other = 'AV-' + name[2:]
            if name.startswith('V-') and other in by:
                same[name + ' vs ' + other] = ([c['id'] for c in by[name]['selected']] ==
                                             [c['id'] for c in by[other]['selected']])
        result = {'video_id': vid, 'conditions': geometry, 'identical_v_av': same,
                  'evidence_coverage_counts': [{'evidence': e, 'coverage': c, 'count': n}
                                               for (e, c), n in sorted(states.items())]}
        target = output / (vid + '.json')
        write_bound(target, result)
        reports[vid] = {'path': str(target), 'sha256': sha(target)}
    write_bound(output / 'summary.json', {
        'scope': 'label-free mechanism proxies; not human or reference quality',
        'selection_sha256': sha(root / 'selection.json'),
        'input_freeze_sha256': sha(root / 'input-freeze.json'),
        'audit_code_sha256': sha(Path(__file__)),
        'videos': reports,
        'evidence_coverage_counts': [{'evidence': e, 'coverage': c, 'count': n}
                                   for (e, c), n in sorted(counts.items())]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    audit(args.root, args.output)
