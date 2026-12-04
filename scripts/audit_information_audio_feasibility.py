#!/usr/bin/env python
"""Explain initial scheduling feasibility for every nonzero audio penalty."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--selection-module',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    prepared=json.loads((args.root/'prepared.json').read_text())
    if prepared['qa']:raise ValueError('this diagnostic concerns AD playback constraints')
    spec=importlib.util.spec_from_file_location('frozen_selection',args.selection_module)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    videos={v['video_id']:v for v in prepared['videos']}
    selections=json.loads((args.root/'selection.json').read_text())
    rows=[]
    hashes={str(p):sha(p) for p in (args.root/'prepared.json',args.root/'selection.json',args.selection_module)}
    for path in sorted((args.root/'facts').glob('*.json')):
        c=json.loads(path.read_text())
        if c.get('error') or not any(f['coverage'] in ('full','partial') for f in c['facts']):continue
        hashes[str(path)]=sha(path)
        v=videos[c['video_id']]
        seconds=float(c.get('tts_duration_seconds',c.get('estimated_seconds',5.)))
        start=module.available_slot(c['event_time'],seconds,v['gaps'],[],v['duration'])
        rows.append({'id':c['id'],'video_id':c['video_id'],'event_time':c['event_time'],
            'facts':c['facts'],'reserved_seconds':seconds,'initial_available_start':start,
            'within_total_cap':seconds<=.2*v['duration']+1e-8,
            'selected_by':[s['condition'] for s in selections if s['video_id']==c['video_id']
                           and any(x['id']==c['id'] for x in s['selected'])]})
    result={'scope':'All nonzero-coverage candidates; feasibility before any other narration is placed',
            'policy':'reporting-only; no selections or generation outputs changed',
            'source_sha256':hashes,'audit_implementation_sha256':sha(Path(__file__)),
            'candidates':rows}
    with args.output.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
