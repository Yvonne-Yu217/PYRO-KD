#!/usr/bin/env python
"""Summarize a completed candidate audit while preserving its full-file hash."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    raw = args.input.read_bytes()
    audit = json.loads(raw)
    videos = audit['videos']
    count = sum(v['candidates'] for v in videos)
    assert count == len(audit['fact_files_sha256'])
    distributions = {}
    for key in ('importance', 'coverage', 'errors'):
        counter = Counter()
        for v in videos:
            counter.update(v[key])
        distributions[key] = dict(sorted(counter.items()))
    comparisons = defaultdict(list)
    for row in audit['selection_comparisons']:
        comparisons[(row['a'], row['b'])].append(row)
    temporal = defaultdict(list)
    for row in audit['temporal_coverage']:
        temporal[row['condition']].append(row)
    summary = {
        'scope': audit['scope'],
        'full_audit_file': args.input.name,
        'full_audit_sha256': hashlib.sha256(raw).hexdigest(),
        'summarizer_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'prepared_sha256': audit['prepared_sha256'],
        'selection_sha256': audit['selection_sha256'],
        'video_count': len(videos), 'candidates': count,
        'valid': sum(v['valid'] for v in videos),
        **distributions,
        'selection_comparisons': [
            {'a': a, 'b': b, 'videos': len(rows),
             'identical_sets': sum(r['identical'] for r in rows),
             'identical_order': sum(r['identical_order'] for r in rows),
             'mean_jaccard': statistics.mean(r['selected_jaccard'] for r in rows
                                              if r['selected_jaccard'] is not None)}
            for (a, b), rows in comparisons.items()],
        'temporal_coverage': {
            name: {'videos': len(rows),
                   'selected_counts': dict(sorted(Counter(r['selected'] for r in rows).items())),
                   'mean_occupied_minute_bins': statistics.mean(r['occupied_minute_bins'] for r in rows),
                   'mean_event_span_seconds': statistics.mean(r['event_span_seconds'] for r in rows)}
            for name, rows in temporal.items()},
        'costs': audit['costs'], 'cost_scope': audit['cost_scope'],
        'videos': videos,
        'nonzero_coverage_candidates': audit['nonzero_coverage_candidates'],
    }
    with args.output.open('x') as f:
        json.dump(summary, f, indent=2)
        f.write('\n')
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ('videos', 'nonzero_coverage_candidates')}, indent=2))


if __name__ == '__main__':
    main()
