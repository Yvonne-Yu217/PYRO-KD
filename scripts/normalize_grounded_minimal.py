#!/usr/bin/env python3
"""Uniform two-field serialization diagnostic; never shorten or revise model claims."""
import argparse
import json
from pathlib import Path
import re
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.normalize_grounded_actions import normalize
from scripts.probe_grounded_minimal import parse_result

POLICY = 'Accept exactly caption and evidence_frames labeled lines, optional blank whitespace, and optional JSON-quoted caption; no content repair'


def parse_labeled(result):
    strict = parse_result(result)
    if result.get('error') or not strict['error']:
        return strict
    raw = result.get('text', '')
    match = re.fullmatch(r'caption:[ \t]*([^\n]+)\n\s*evidence_frames:[ \t]*(\[[^\n]*\])\s*', raw.strip())
    if not match:
        return strict
    try:
        caption, positions = match.groups()
        caption = caption.strip()
        if caption.startswith('"') or caption.endswith('"'):
            caption = json.loads(caption)
        value = {'caption':caption, 'evidence_frames':json.loads(positions)}
        compatible = parse_result({'text':json.dumps(value)})
        compatible['raw_text'] = raw
        return compatible
    except (ValueError, TypeError):
        return strict


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(normalize(a.source,a.output,variant='minimal4',strict_parser=parse_result,
        compatible_parser=parse_labeled, policy=POLICY, entry_script=__file__,
        parser_script=Path(__file__).with_name('probe_grounded_minimal.py'))))
