#!/usr/bin/env python3
"""Export already-scored QA rows for review without publishing question text."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paired = json.loads((args.root / 'qa-paired.json').read_text())
    sources, rows = {}, []
    for name in paired['accuracy']:
        rp = args.root / 'qa-evaluation' / (name + '.json')
        pp = args.root / 'qa-predictions' / (name + '.jsonl')
        ip = args.root / 'qa-inputs' / (name + '.jsonl')
        report = json.loads(rp.read_text())
        assert report['input_sha256'] == sha(pp)
        inputs = {r['id']: r for r in map(json.loads, ip.read_text().splitlines())}
        predictions = {r['id']: r for r in map(json.loads, pp.read_text().splitlines())}
        assert {r['id'] for r in report['rows']} == set(inputs)
        assert len(report['rows']) == paired['denominator']
        assert sum(r['correct'] for r in report['rows']) == round(paired['accuracy'][name]*paired['denominator'])
        for row in sorted(report['rows'], key=lambda r: r['id']):
            evidence = inputs[row['id']]
            prediction = predictions.get(row['id'], {})
            rows.append({'condition': name, 'question_id': row['id'],
                         'video_id': row['video_id'], 'answer_index': row['answer_index'],
                         'predicted_index': row['predicted_index'], 'correct': int(row['correct']),
                         'status': row['status'], 'model_output': prediction.get('output'),
                         'k_realized': evidence['k_realized'], 'frames': len(evidence['frames'])})
        sources.update({str(p): sha(p) for p in (rp, pp, ip)})
    with args.output.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    provenance = {'scope': 'Per-question scored outputs; option indices are zero-based; no question or option text',
                  'rows': len(rows), 'csv_sha256': sha(args.output),
                  'exporter_sha256': sha(Path(__file__)), 'source_sha256': sources}
    with args.output.with_suffix('.provenance.json').open('x') as stream:
        json.dump(provenance, stream, indent=2)
        stream.write('\n')
    print(json.dumps({'rows': len(rows), 'csv_sha256': provenance['csv_sha256']}))


if __name__ == '__main__':
    main()
