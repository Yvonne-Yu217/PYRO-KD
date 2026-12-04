"""Reuse verified visual/importance/caption calls for the coverage-only dev revision.

The parent must have completed both priors. Old coverage requests and all old
selections/generations remain in the parent; only reusable evidence is copied.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_information_value as run
from src.generation.prompts import build_prompt

PARENT='8a2b542d1a4ceb4e01cbb475ed1747894c0a9602'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',required=True,type=Path);p.add_argument('--target',required=True,type=Path)
    args=p.parse_args();repo=Path(__file__).resolve().parents[1]
    old_script=subprocess.check_output(['git','show',PARENT+':scripts/run_information_value.py'],cwd=repo)
    old_nodes={n.name:n for n in ast.parse(old_script).body if isinstance(n,ast.FunctionDef)}
    new_nodes={n.name:n for n in ast.parse((repo/'scripts/run_information_value.py').read_text()).body if isinstance(n,ast.FunctionDef)}
    for name in ('prepare','do_select','generate','request','get_backend','prior_examples','scalar_reply','digest','evaluate'):
        if ast.dump(old_nodes[name])!=ast.dump(new_nodes[name]):raise ValueError('incompatible function: '+name)
    unchanged=['src/selection/information_value.py','src/generation/prompts.py',
               'src/generation/backends.py','src/generation/hf_vlm.py','src/generation/priors.py']
    for name in unchanged:
        if subprocess.check_output(['git','show',PARENT+':'+name],cwd=repo)!=(repo/name).read_bytes():
            raise ValueError('dependency changed: '+name)
    guard=json.loads((args.source/'implementation.json').read_text())
    if guard['scripts/run_information_value.py']!=hashlib.sha256(old_script).hexdigest():
        raise ValueError('unexpected parent model code')
    data=run.read(args.source/'prepared.json');spec=data['config']['models']['qwen']
    selected=run.read(args.source/'selection.json')
    expected=sum(s['realized_k'] for s in selected)
    for prior in ('P0','P1'):
        rows=[json.loads(l) for l in (args.source/f'generations-{prior}.jsonl').read_text().splitlines()]
        if len(rows)!=expected or len({r['id'] for r in rows})!=expected:raise ValueError('parent prior incomplete')
    class CacheOnly:
        model_id=spec['model'];max_side=spec['max_side']
        def generate(self,*a,**k):raise ValueError('missing compatible cached request')
    backend=CacheOnly()
    for video in data['videos']:
        for c in video['candidates']:
            fact=run.read(args.source/'facts'/(run.digest(c['id'])+'.json'))
            if fact['input_hash']!=run.digest(c):raise ValueError('candidate changed')
            visual=run.request(backend,args.source,c['id']+':visual-description',
                       build_prompt('P0',c['event_time'],4,2.,15),c['frames'],max_tokens=128)
            if not fact.get('error'):
                if visual['text']!=fact['facts'][0]['text']:raise ValueError('visual statement changed')
                rating=run.request(backend,args.source,c['id']+':importance',
                           run.IMPORTANCE_PROMPT+json.dumps(visual['text']),max_tokens=16)
                if int(run.scalar_reply(rating['text'],{'1','2','3'}))!=fact['facts'][0]['importance']:
                    raise ValueError('importance changed')
    if args.target.exists():raise FileExistsError('preserve prior output identity')
    args.target.mkdir(parents=True)
    copied={}
    paths=[args.source/'prepared.json',*sorted((args.source/'facts').glob('*.json')),
           *[f for f in sorted((args.source/'requests').glob('*.json')) if not run.read(f)['id'].endswith(':coverage')]]
    for path in paths:
        rel=path.relative_to(args.source);target=args.target/rel;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target);copied[str(rel)]=sha(path)
        if sha(target)!=copied[str(rel)]:raise ValueError('copy mismatch')
    metadata={'complete':True,'reason':'coverage-only development revision','parent_git_sha':PARENT,
              'source':str(args.source),'copied_sha256':copied,'new_model_calls':0,
              'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
              'parent_generation_sha256':{p:sha(args.source/f'generations-{p}.jsonl') for p in ('P0','P1')}}
    (args.target/'migration.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({'complete':True,'copied_files':len(copied),'new_model_calls':0}))


if __name__=='__main__':main()
