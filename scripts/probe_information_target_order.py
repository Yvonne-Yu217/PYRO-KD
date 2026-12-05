#!/usr/bin/env python3
"""Development input-order control, reusing all context-probe images and cases."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_information_context import SUPPORT, checked_text, frame_instruction, sha
from scripts.run_information_value import digest, get_backend, read, request
from src.experiments.io import write_json
from src.generation.prompts import build_prompt

PARENT_SHA = '79d60e3b4a0163ab9da32dabf6f9da8f033331a5e6d14a65c599d95c2dd6eccf'


def target_last(case):
    target = {f['path'] for f in case['target_frames']}
    frames = case['context_frames']
    if len(target) != 4 or len({f['path'] for f in frames}) != 8:
        raise ValueError('expected four distinct target and eight distinct total images')
    context = [f for f in frames if f['path'] not in target]
    targets = [f for f in frames if f['path'] in target]
    if len(context) != 4 or len(targets) != 4:
        raise ValueError('missing target or context images')
    return sorted(context,key=lambda f:f['timestamp'])+sorted(targets,key=lambda f:f['timestamp'])


def order_prompt(case):
    frames = target_last(case)
    target = {f['path'] for f in case['target_frames']}
    roles = ', '.join(f"{i+1}={f['timestamp']:.2f}s"
                      + (' TARGET' if f['path'] in target else ' context')
                      for i,f in enumerate(frames))
    instruction = ('These images are grouped: context frames first, then TARGET frames. '
                   'Timestamps give chronological order. Frame positions: '+roles+'.\n')
    span = max(f['timestamp'] for f in frames)-min(f['timestamp'] for f in frames)
    return instruction+build_prompt('P0',case['event_time'],8,span,15)+(
        '\nDescribe only the TARGET frames; other frames supply context.')


def prepare(parent, output):
    if sha(parent/'manifest.json') != PARENT_SHA:
        raise ValueError('different parent case freeze')
    m,r = read(parent/'manifest.json'),read(parent/'results.json')
    if r['manifest_sha256'] != PARENT_SHA or len(r['rows']) != 96:
        raise ValueError('incomplete parent results')
    expected = {(c['id'],v) for c in m['cases'] for v in ('direct4','direct8','dense4','dense8')}
    if {(x['case_id'],x['variant']) for x in r['rows']} != expected:
        raise ValueError('parent rows changed')
    cases = []
    for c in m['cases']:
        for name,value in c['image_sha256'].items():
            if sha(Path(name)) != value:
                raise ValueError('image changed: '+name)
        cases.append({**c,'ordered_frames':target_last(c),'prompt':order_prompt(c)})
    result = {'schema':'target-order-probe-v1', 'scope':'same development cases and images',
              'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'script_sha256':sha(Path(__file__)), 'parent_manifest_sha256':PARENT_SHA,
              'parent_results_sha256':sha(parent/'results.json'),
              'config':m['config'],'cases':cases,
              'support_prompt':SUPPORT,
              'controls':[x for x in r['rows'] if x['variant'] in ('direct4','direct8')]}
    path=output/'manifest.json'
    if path.exists():
        if read(path) != result: raise ValueError('source/input changed; use a new output directory')
    else: write_json(path,result)
    return result


def run(manifest, output):
    backend=get_backend(manifest['config'])
    rows=list(manifest['controls'])
    for case in manifest['cases']:
        ident=case['id']+':target-last8'
        result=request(backend,output,ident,case['prompt'],
                       [f['path'] for f in case['ordered_frames']],max_tokens=128)
        row={'case_id':case['id'],'variant':'target_last8','cohorts':case['cohorts'],
             **checked_text(result,15),'observation':None}
        if row['error'] is None:
            judged=request(backend,output,ident+':support',
                           frame_instruction(case,True)+SUPPORT+json.dumps(row['text']),
                           [f['path'] for f in case['context_frames']],max_tokens=16)
            label=judged.get('text','').strip().lower().rstrip('.')
            row['support_judge']=label if not judged.get('error') and label in (
                'supported','unsupported','uncertain') else 'judge_failure'
            row['support_judge_error']=judged.get('error')
        rows.append(row)
        write_json(output/'rows'/(digest(ident)+'.json'),row)
        print(json.dumps({'case':case['id'],'error':row['error']}),flush=True)
    write_json(output/'results.json',{'manifest_sha256':sha(output/'manifest.json'),'rows':rows})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    m=prepare(args.parent,args.output)
    print(json.dumps({'cases':len(m['cases']),'manifest_sha256':sha(args.output/'manifest.json')}),flush=True)
    if not args.prepare_only:run(m,args.output)


if __name__=='__main__':main()
