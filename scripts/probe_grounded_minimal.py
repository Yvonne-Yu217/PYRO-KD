#!/usr/bin/env python3
"""Prospective output-contract ablation; no semantic repair of the v1 responses."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_grounded_actions import prepare, run, sha

VARIANT = 'minimal4'
PROMPT = '''Describe only the observable content of these four TARGET frames.
They are chronological samples from one two-second interval and may contain shot cuts.
Do not interpret a cut to another person or scene as one subject changing state.
An action must have consistent subject/object evidence within the same visible event.
Compare the visible subject/object state across the supporting frames. Distinguish
actual changes from camera movement, occlusion and uncertainty.
Prefer the main observable action or interaction. When no action is established,
describe a useful visible state or spatial relation. Do not invent an action merely
because an object could be used for it. Do not infer intentions, emotions, speech,
identities, offscreen causes, or events before/after these target images.
Use actor and object descriptions only as specific as the images support.
Return one JSON object with exactly two fields:
caption: one factual audio description, at most 15 space-separated words.
evidence_frames: a list of actual integer frame positions from 1 to 4 supporting
the description, in increasing order with no duplicates.
Cite at least two supporting frames for a changing action. A static fact can cite
one or more frames. Report only the caption and evidence_frames, no explanation.
'''


def parse_result(result):
    raw = result.get('text', '')
    row = {'text': '', 'words': 0, 'error': result.get('error'),
           'raw_text': raw, 'observation': None}
    if row['error']:
        return row
    try:
        serialized = raw.strip()
        for opening in ('```json\n', '```\n'):
            if serialized.startswith(opening) and serialized.endswith('\n```'):
                serialized = serialized[len(opening):-4]
                break
        value = json.loads(serialized)
        if not isinstance(value, dict) or set(value) != {'caption', 'evidence_frames'}:
            raise ValueError('exact minimal schema required')
        caption, evidence = value['caption'], value['evidence_frames']
        if not isinstance(caption, str) or not caption.strip() or len(caption.split()) > 15:
            raise ValueError('caption must contain 1..15 words')
        if (not isinstance(evidence, list) or not evidence
                or any(type(i) is not int or not 1 <= i <= 4 for i in evidence)
                or len(set(evidence)) != len(evidence) or evidence != sorted(evidence)):
            raise ValueError('evidence must contain ordered distinct target positions 1..4')
        # Action support is checked in visual review, not inferred from syntax.
        row.update(text=caption.strip(), words=len(caption.split()), observation=value)
    except (ValueError, TypeError) as exc:
        row['error'] = 'schema: '+str(exc)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prepare-only', action='store_true')
    args = p.parse_args()
    m = prepare(args.parent, args.output, prompt=PROMPT, variant=VARIANT,
                schema='evidence-indexed-minimal-probe-v2', entry_script=__file__)
    print(json.dumps({'cases': len(m['cases']), 'manifest_sha256': sha(args.output/'manifest.json')}), flush=True)
    if not args.prepare_only:
        run(m, args.output, parser=parse_result, variant=VARIANT)


if __name__ == '__main__':
    main()
