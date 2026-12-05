#!/usr/bin/env python3
"""Derive an explicitly versioned JSON-wrapper analysis with zero new model calls."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_grounded_actions import parse_result
from scripts.run_information_value import read, digest
from scripts.probe_information_context import sha
from scripts.review_information_context import bound_rows
from src.experiments.io import write_json


def normalize(source, output, *, variant='grounded4', strict_parser=parse_result,
              compatible_parser=None, policy='Accept one whole-response enclosing JSON Markdown fence; no content repair',
              entry_script=None, parser_script=None):
    if source.resolve() == output.resolve() or output.exists():
        raise ValueError('use a new, separate derived output directory')
    m, r = read(source/'manifest.json'), read(source/'results.json')
    if r['manifest_sha256'] != sha(source/'manifest.json'):
        raise ValueError('source manifest mismatch')
    bound_rows(m, r, ('direct4', variant))
    cases = {c['id']: c for c in m['cases']}
    records, hashes = [], {}
    for row in r['rows']:
        if row['variant'] == 'direct4':
            records.append(copy.deepcopy(row)); continue
        ident = row['case_id']+':'+variant
        path = source/'requests'/(digest(ident)+'.json')
        request = read(path); spec = request['request']; case = cases[row['case_id']]
        if (request['id'] != ident or request['fingerprint'] != digest(spec)
                or spec['prompt'] != case['prompt']
                or spec['images'] != [f['path'] for f in case['target_frames']]
                or spec['image_sha256'] != [case['image_sha256'][p] for p in spec['images']]):
            raise ValueError('request provenance mismatch')
        strict = strict_parser(request['result'])
        if any(row[k] != value for k, value in strict.items()):
            raise ValueError('strict result changed')
        compatible = (compatible_parser(request['result']) if compatible_parser
                      else parse_result(request['result'], allow_json_fence=True))
        records.append({**row, **compatible, 'strict_error': row['error']})
        hashes[ident] = sha(path)
    new = copy.deepcopy(m)
    new['serialization_analysis'] = {
        'policy': policy,
        'source_manifest_sha256': sha(source/'manifest.json'),
        'source_results_sha256': sha(source/'results.json'),
        'source_requests_sha256': hashes, 'new_model_calls': 0,
        'analysis_git_sha': subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'analysis_script_sha256': sha(Path(entry_script or __file__)),
        'normalization_core_sha256': sha(Path(__file__)),
        'parser_script_sha256': sha(Path(parser_script or Path(__file__).with_name('probe_grounded_actions.py')))}
    output.mkdir(parents=True)
    write_json(output/'manifest.json', new)
    write_json(output/'results.json', {'manifest_sha256': sha(output/'manifest.json'), 'rows': records})
    shutil.copyfile(source/'contact-sheets.json', output/'contact-sheets.json')
    summary = {'source_results_sha256': sha(source/'results.json'),
               'derived_results_sha256': sha(output/'results.json'), 'new_model_calls': 0,
               'strict_failures': sum(bool(x['error']) for x in r['rows'] if x['variant']==variant),
               'compatible_failures': sum(bool(x['error']) for x in records if x['variant']==variant),
               'cases': len(cases), 'gate_status': 'requires visual review'}
    write_json(output/'serialization-summary.json', summary)
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(normalize(args.source, args.output)))
