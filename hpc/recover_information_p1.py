"""One-time, audited recovery of the training-exemplar loader bug in 6387fb1.

Copy completed inference into a new directory only after checking unchanged
selection/fact logic. Rebuild all P0 requests against a backend that refuses
inference, compare every result, then retain the original P0 bytes.
"""
import argparse
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_information_value as run

PARENT='6387fb194b131632fc5f578fa85ddf5022259d1d'


def sha(data): return hashlib.sha256(data).hexdigest()
def functions(text): return {n.name:n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--target',required=True,type=Path)
    args=parser.parse_args()
    repo=Path(__file__).resolve().parents[1]
    script='scripts/run_information_value.py'
    selector='src/selection/information_value.py'
    old={p:subprocess.check_output(['git','show',PARENT+':'+p],cwd=repo) for p in (script,selector)}
    guard=json.loads((args.source/'implementation.json').read_text())
    if guard!={p:sha(value) for p,value in old.items()}: raise ValueError('unexpected parent implementation')
    if old[selector]!=(repo/selector).read_bytes(): raise ValueError('selection logic changed')
    before,after=functions(old[script]),functions((repo/script).read_text())
    for name in ('prepare','facts','do_select','request','get_backend','scalar_reply','digest','evaluate'):
        if ast.dump(before[name])!=ast.dump(after[name]): raise ValueError('incompatible function: '+name)
    for module in (before,after):
        module['generate'].body=[n for n in module['generate'].body if not
            (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='exemplars' for t in n.targets))]
    if ast.dump(before['generate'])!=ast.dump(after['generate']): raise ValueError('generation logic changed beyond exemplar loading')
    if args.target.exists(): raise FileExistsError('preserve prior recovery directory')
    inputs={str(p.relative_to(args.source)):sha(p.read_bytes()) for p in args.source.rglob('*') if p.is_file()}
    shutil.copytree(args.source,args.target)
    (args.target/'implementation.json').rename(args.target/'parent-implementation.json')
    prepared=run.read(args.target/'prepared.json');cfg=prepared['config']
    run.prior_examples(cfg,args.target,'P1')
    spec=cfg['models']['qwen']
    class CacheOnly:
        model_id=spec['model'];max_side=spec['max_side']
        def generate(self,*args,**kwargs): raise ValueError('recovery would require new inference')
    backend=CacheOnly()
    from src.generation.prompts import build_prompt
    for video in prepared['videos']:
        for c in video['candidates']:
            run.request(backend,args.target,c['id']+':visual-description',
                build_prompt('P0',c['event_time'],4,2.,15),c['frames'],max_tokens=128)
    options=SimpleNamespace(prior='P0',limit=None)
    with contextlib.redirect_stdout(io.StringIO()):
        run.facts(cfg,args.target,options,backend)
        run.generate(cfg,args.target,options,backend)
    original=args.source/'generations-P0.jsonl';replayed=args.target/original.name
    a=[json.loads(l) for l in original.read_text().splitlines()]
    b=[json.loads(l) for l in replayed.read_text().splitlines()]
    if a!=b: raise ValueError('cached P0 replay differs')
    replayed.write_bytes(original.read_bytes())
    metadata={'complete':True,'reason':'P1 training-exemplar schema loader only',
        'parent_git_sha':PARENT,'recovery_git_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),
        'source':str(args.source),'copied_sha256':inputs,'verified_p0_rows':len(a),
        'p0_sha256':sha(replayed.read_bytes()),'new_model_calls':0}
    (args.target/'migration.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps({k:v for k,v in metadata.items() if k!='copied_sha256'}))


if __name__=='__main__':main()
