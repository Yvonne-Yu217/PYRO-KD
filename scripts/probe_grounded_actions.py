#!/usr/bin/env python3
"""Frozen four-frame development probe; evidence positions are model claims, not labels."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_information_context import frame_instruction, sha
from scripts.probe_information_target_order import PARENT_SHA
from scripts.run_information_value import digest, get_backend, read, request
from src.experiments.io import write_json

VARIANT = 'grounded4'
PROMPT = '''Describe only the observable content of these four TARGET frames.
They are chronological samples from one two-second interval and may contain shot cuts.
Do not interpret a cut to another person or scene as one subject changing state.
An action must have consistent subject/object evidence within the same visible event.
First compare the visible subject/object state in the earliest and latest supporting
frames. Distinguish actual changes from camera movement, occlusion and uncertainty.
Prefer the main observable action or interaction. When no action is established,
describe a useful visible state or spatial relation. Do not invent an action merely
because an object could be used for it. Do not infer intentions, emotions, speech,
identities, offscreen causes, or events before/after these target images.
Use actor and object descriptions only as specific as the images support.
Return one JSON object, no explanation, with exactly these fields:
{"kind":"action or state","actor":"short visible subject",
 "action":"observable verb phrase, or none for a state",
 "object":"short visible object, or none",
 "before":"short visible state in the earliest cited frame",
 "after":"short visible state in the latest cited frame",
 "evidence_frames":[1,4],"caption":"one factual audio description"}
Use actual integer frame positions from 1 to 4. An action requires at least two
distinct frames showing its development; a state can cite one or more frames.
If change is unclear, choose state, action none, and equal before/after text.
The caption must express the same supported content, at most 15 space-separated
words. Each other text field has at most 12 words. Do not repeat the schema example.
'''


def parse_result(result, allow_json_fence=False):
    """Keep malformed, failed and over-limit requests in the result denominator."""
    raw = result.get('text', '')
    row = {'text': '', 'words': 0, 'error': result.get('error'),
           'raw_text': raw, 'observation': None}
    if row['error']:
        return row
    try:
        serialized = raw.strip()
        if allow_json_fence:
            for opening in ('```json\n', '```\n'):
                if serialized.startswith(opening) and serialized.endswith('\n```'):
                    serialized = serialized[len(opening):-4]
                    break
        value = json.loads(serialized)
        fields = {'kind', 'actor', 'action', 'object', 'before', 'after',
                  'evidence_frames', 'caption'}
        if not isinstance(value, dict) or set(value) != fields:
            raise ValueError('exact action schema required')
        if value['kind'] not in ('action', 'state'):
            raise ValueError('kind must be action or state')
        for key in fields - {'evidence_frames'}:
            if not isinstance(value[key], str) or not value[key].strip():
                raise ValueError('missing text field: '+key)
            limit = 15 if key == 'caption' else 12
            if len(value[key].split()) > limit:
                raise ValueError('word limit: '+key)
        evidence = value['evidence_frames']
        if (not isinstance(evidence, list) or not evidence
                or any(type(i) is not int or not 1 <= i <= 4 for i in evidence)
                or len(set(evidence)) != len(evidence) or evidence != sorted(evidence)):
            raise ValueError('evidence must contain ordered distinct target positions 1..4')
        if value['kind'] == 'action':
            if len(evidence) < 2 or value['action'].strip().lower() == 'none':
                raise ValueError('action requires two evidence positions and an action')
        elif (value['action'].strip().lower() != 'none'
              or value['before'].strip() != value['after'].strip()):
            raise ValueError('state requires no claimed change')
        row.update(text=value['caption'].strip(), words=len(value['caption'].split()),
                   observation=value)
    except (ValueError, TypeError) as exc:
        row['error'] = 'schema: '+str(exc)
    return row


def prepare(parent, output, *, prompt=PROMPT, variant=VARIANT,
            schema='evidence-indexed-action-probe-v1', entry_script=None):
    if sha(parent/'manifest.json') != PARENT_SHA:
        raise ValueError('different parent case freeze')
    m, r = read(parent/'manifest.json'), read(parent/'results.json')
    expected = {(c['id'], v) for c in m['cases']
                for v in ('direct4', 'direct8', 'dense4', 'dense8')}
    actual = {(x['case_id'], x['variant']) for x in r['rows']}
    if r['manifest_sha256'] != PARENT_SHA or len(r['rows']) != len(actual) or actual != expected:
        raise ValueError('incomplete or changed parent results')
    if len(m['cases']) != 24 or sum('systematic' in c['cohorts'] for c in m['cases']) != 20:
        raise ValueError('wrong development membership')
    cases = []
    for c in m['cases']:
        frames = c['target_frames']
        if len(frames) != 4 or len({f['path'] for f in frames}) != 4:
            raise ValueError('four distinct target images required')
        if [f['timestamp'] for f in frames] != sorted(f['timestamp'] for f in frames):
            raise ValueError('target images must be chronological')
        for f in frames:
            if sha(Path(f['path'])) != c['image_sha256'][f['path']]:
                raise ValueError('target image changed')
        cases.append({**c, 'prompt': frame_instruction(c, False)+prompt})
    manifest = {'schema': schema, 'scope': 'development only',
                'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'script_sha256': sha(Path(entry_script or __file__)), 'parent_manifest_sha256': PARENT_SHA,
                'parent_results_sha256': sha(parent/'results.json'), 'config': m['config'],
                'cases': cases, 'controls': [x for x in r['rows'] if x['variant'] == 'direct4'],
                'variants': ['direct4', variant], 'max_new_tokens': 256,
                'grounding_warning': 'Model evidence indices require independent visual review.'}
    output.mkdir(parents=True, exist_ok=True)
    path = output/'manifest.json'
    if path.exists():
        if read(path) != manifest:
            raise ValueError('source/input changed; use a new output identity')
    else:
        write_json(path, manifest)
    # These exact sheets and target fact positions were used in the prior review.
    shutil.copyfile(parent/'contact-sheets.json', output/'contact-sheets.json')
    return manifest


def run(manifest, output, *, parser=parse_result, variant=VARIANT):
    backend = get_backend(manifest['config'])
    rows = list(manifest['controls'])
    for case in manifest['cases']:
        ident = case['id']+':'+variant
        result = request(backend, output, ident, case['prompt'],
                         [f['path'] for f in case['target_frames']],
                         max_tokens=manifest['max_new_tokens'])
        row = {'case_id': case['id'], 'variant': variant, 'cohorts': case['cohorts'],
               **parser(result)}
        rows.append(row)
        write_json(output/'rows'/(digest(ident)+'.json'), row)
        print(json.dumps({'case': case['id'], 'error': row['error']}), flush=True)
    write_json(output/'results.json', {'manifest_sha256': sha(output/'manifest.json'), 'rows': rows})
    write_json(output/'completion.json', {
        'cases': len(manifest['cases']), 'new_rows': len(rows)-len(manifest['controls']),
        'generation_failures': sum(bool(r['error']) for r in rows if r['variant'] == variant),
        'results_sha256': sha(output/'results.json'),
        'status': 'inference complete; visual review and development gate pending'})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    m = prepare(args.parent, args.output)
    print(json.dumps({'cases': len(m['cases']), 'manifest_sha256': sha(args.output/'manifest.json')}), flush=True)
    if not args.prepare_only:
        run(m, args.output)


if __name__ == '__main__':
    main()
