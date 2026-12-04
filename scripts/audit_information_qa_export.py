#!/usr/bin/env python3
"""Audit temporal coverage after the frozen matched-K export, without labels."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    prepared = json.loads((root / 'prepared.json').read_text())
    assert prepared['qa']
    videos = {v['video_id']: v for v in prepared['videos']}
    selections = json.loads((root / 'selection.json').read_text())
    by = {(s['condition'], s['video_id']): s for s in selections}
    exports = {}
    sources = {str(root / p): sha(root / p) for p in ('prepared.json', 'selection.json')}
    for path in sorted((root / 'qa-inputs').glob('*.jsonl')):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert len({r['id'] for r in rows}) == len(rows)
        per_video = defaultdict(list)
        for row in rows:
            assert row['selector'] == path.stem and row['audio_context'] == 'none'
            assert len(row['frames']) == 4 * row['k_realized']
            assert len(row['selected_times']) == row['k_realized']
            assert row['selected_times'] == sorted(row['selected_times'])
            per_video[row['video_id']].append(row)
        assert set(per_video) == set(videos)
        for same_video in per_video.values():
            assert all(row['selected_times'] == same_video[0]['selected_times'] for row in same_video)
        exports[path.stem] = {vid: rows[0] for vid, rows in per_video.items()}
        sources[str(path)] = sha(path)
    assert 'U-matched' in exports and len(exports) >= 3
    rows = []
    for vid, video in videos.items():
        ks = {ev[vid]['k_realized'] for ev in exports.values()}
        assert len(ks) == 1
        k = ks.pop()
        assert k == min(len(by[name, vid]['selected']) for name in exports if name != 'U-matched')
        for name, exported in exports.items():
            times = exported[vid]['selected_times']
            before = None if name == 'U-matched' else by[name, vid]['selected']
            if before is not None:
                expected = sorted(c['event_time'] for c in sorted(before, key=lambda c: (-c['marginal_utility'], c['id']))[:k])
                assert times == expected
            bins = {int(t // 60) for t in times}
            pre_bins = {int(c['event_time'] // 60) for c in before} if before is not None else None
            rows.append({'condition': name, 'video_id': vid, 'exported_k': k,
                         'pre_export_k': len(before) if before is not None else None,
                         'removed_moments': len(before)-k if before is not None else None,
                         'occupied_minute_bins': len(bins),
                         'pre_export_occupied_minute_bins': len(pre_bins) if pre_bins is not None else None,
                         'lost_minute_bins': sorted(pre_bins-bins) if pre_bins is not None else None,
                         'event_span_seconds': max(times)-min(times) if times else 0.})
    summary = {}
    for name in exports:
        rs = [r for r in rows if r['condition'] == name]
        summary[name] = {'videos': len(rs), 'total_exported_moments': sum(r['exported_k'] for r in rs),
                         'total_removed_moments': sum(r['removed_moments'] or 0 for r in rs) if name != 'U-matched' else None,
                         'videos_losing_minute_bins': sum(bool(r['lost_minute_bins']) for r in rs),
                         'mean_occupied_minute_bins': statistics.mean(r['occupied_minute_bins'] for r in rs),
                         'mean_event_span_seconds': statistics.mean(r['event_span_seconds'] for r in rs)}
    result = {'scope': 'Post-export evidence geometry; no question correctness or semantic quality scoring',
              'source_sha256': sources, 'auditor_sha256': sha(Path(__file__)),
              'summary': summary, 'videos': rows}
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
