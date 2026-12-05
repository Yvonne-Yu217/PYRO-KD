#!/usr/bin/env python3
"""Rerun identical utilities at a frozen common K; never trim selected evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_information_value import digest, read, uses_audio
from src.selection.information_value import select
from src.generation.qa import build_qa_prompt, reject_labels
from src.utils.media import load_manifest, frame_window, cache_is_current, cache_is_complete
from src.experiments.io import write_json


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def rows(path):return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
def bins(times):return sorted({int(t//60) for t in times})


def fixed_budgets(inputs, video_ids):
    budgets={}
    memberships=None
    for name,rs in inputs.items():
        if len({r['id'] for r in rs})!=len(rs):raise ValueError('duplicate question')
        ids={(r['id'],r['video_id']) for r in rs}
        if memberships is not None and ids!=memberships:raise ValueError('different question membership')
        memberships=ids
        if {r['video_id'] for r in rs}!=set(video_ids):raise ValueError('different video membership')
        for r in rs:
            reject_labels(r)
            k=r['k_realized']
            if type(k) is not int or k<=0 or len(r['frames'])!=4*k:raise ValueError('invalid budget')
            if r['video_id'] in budgets and budgets[r['video_id']]!=k:raise ValueError('unmatched prior budgets')
            budgets[r['video_id']]=k
    return budgets


def evidence_equal(a,b):
    return all(a[k]==b[k] for k in ('frames','frame_times','selected_times','k_realized')) and build_qa_prompt(a)==build_qa_prompt(b)


def run(source,output,cache,reference_check=False,coverage_first=False):
    data=read(source/'prepared.json')
    if not data['qa']:raise ValueError('QA only; AD feasibility must not be bypassed')
    variants=[('V-flat',False,'flat'),('V-hierarchical',False,'hierarchical')]
    if uses_audio(data):variants += [('AV-flat',True,'flat'),('AV-hierarchical',True,'hierarchical')]
    names=['U-matched']+[x[0] for x in variants]+(['A_cue-shared','AV_v2-shared'] if uses_audio(data) else [])
    inputs={n:rows(source/'qa-inputs'/(n+'.jsonl')) for n in names}
    budgets=fixed_budgets(inputs,[v['video_id'] for v in data['videos']])
    old={(x['video_id'],x['condition']):x for x in read(source/'selection.json')}
    paths=[source/'prepared.json',source/'selection.json']+[source/'qa-inputs'/(n+'.jsonl') for n in names]
    candidates={}; fact_hashes={}
    for v in data['videos']:
        cs=[]
        for c in v['candidates']:
            p=source/'facts'/(digest(c['id'])+'.json');f=read(p)
            if f['input_hash']!=digest(c):raise ValueError('changed candidate '+c['id'])
            cs.append(f);fact_hashes[c['id']]=sha(p)
        candidates[v['video_id']]=cs
    freeze={'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'script_sha256':sha(Path(__file__)),'selector_sha256':sha(Path('src/selection/information_value.py')),
            'source':str(source),'source_sha256':{str(p):sha(p) for p in paths},
            'facts_digest':digest(fact_hashes),'budgets':budgets,'reference_check':reference_check,
            'coverage_first':coverage_first,
            'scope':'label-free geometry; K frozen from prior matched evidence before selection'}
    output.mkdir(parents=True,exist_ok=True)
    if (output/'input-freeze.json').exists():
        if read(output/'input-freeze.json')!=freeze:raise ValueError('changed source or inputs; use new output')
    else:write_json(output/'input-freeze.json',freeze)
    (output/'facts-index.json').write_text(json.dumps(fact_hashes,sort_keys=True)+'\n')
    new={}; diagnostics=[]
    for v in data['videos']:
        ident=v['video_id'];cs=candidates[ident];k=budgets[ident]
        vp=output/'video-results'/(ident+'.json')
        if vp.exists():
            saved=read(vp)
            if saved['freeze_digest']!=digest(freeze):raise ValueError('stale video checkpoint')
        else:
            new_rows=[];diags=[]
            for name,penalty,mode in variants:
                kw=dict(duration=v['duration'],gaps=v['gaps'],mode=mode,audio_penalty=penalty,qa=True)
                reproduced=select(cs,k=v['k'],cache_novelty=True,**kw)
                baseline=old[ident,name]
                if json.loads(json.dumps(reproduced))!={key:baseline[key] for key in reproduced}:raise ValueError('old selection mismatch '+ident+' '+name)
                if reference_check and reproduced!=select(cs,k=v['k'],**kw):raise ValueError('reference implementation differs')
                chosen=select(cs,k=k,cache_novelty=True,coverage_first=coverage_first,**kw)
                if chosen['realized_k']!=k:raise ValueError('fixed-budget shortfall '+ident+' '+name)
                prior=next(q for q in inputs[name] if q['video_id']==ident)
                prior_bins=bins(prior['selected_times']);now_times=[c['event_time'] for c in chosen['selected']];now_bins=bins(now_times)
                new_rows.append({'video_id':ident,'condition':name,'partial':False,**chosen})
                diags.append({'video_id':ident,'condition':name,'old_requested_k':v['k'],'fixed_k':k,
                              'old_exported_bins':prior_bins,'new_bins':now_bins,'old_bin_count':len(prior_bins),
                              'new_bin_count':len(now_bins),'export_deletions':0,
                              'same_times':prior['selected_times']==now_times,'source_selection_reproduced':True})
            saved={'freeze_digest':digest(freeze),'rows':new_rows,'diagnostics':diags};write_json(vp,saved)
        for row in saved['rows']:new[ident,row['condition']]=row
        diagnostics.extend(saved['diagnostics']);print(json.dumps({'video':ident,'fixed_k':k,'complete':True}),flush=True)
    write_json(output/'selection.json',list(new.values()))
    selected_sha=sha(output/'selection.json');changed=[];reused=[];export_hashes={};images=set()
    (output/'qa-inputs').mkdir(exist_ok=True)
    for name,rs in inputs.items():
        exported=[]
        for q in rs:
            if (q['video_id'],name) not in new:exported.append(q);continue
            times=[c['event_time'] for c in new[q['video_id'],name]['selected']]
            if len(times)!=budgets[q['video_id']]:raise ValueError('export may not trim selected events')
            media=load_manifest(cache/q['video_id'])
            if not cache_is_current(media) or not cache_is_complete(media):raise ValueError('stale media')
            frames=[f for t in times for f in frame_window(media,t,4,2.)]
            row={**q,'frames':[f.path for f in frames],'frame_times':[f.timestamp for f in frames],'selected_times':times}
            if not evidence_equal(q,row):
                row['protocol_status']='exploratory; common K fixed before selection; no export trimming'+('; coverage-first hierarchy' if coverage_first else '')
                row['source_sha256']={**q['source_sha256'],str(output/'selection.json'):selected_sha,
                                      str(source/'qa-inputs'/(name+'.jsonl')):sha(source/'qa-inputs'/(name+'.jsonl'))}
            build_qa_prompt(row);exported.append(row)
        ip=output/'qa-inputs'/(name+'.jsonl')
        if all(evidence_equal(a,b) for a,b in zip(rs,exported)):
            shutil.copyfile(source/'qa-inputs'/(name+'.jsonl'),ip);reused.append(name)
            for directory in ('qa-predictions','qa-evaluation'):
                (output/directory).mkdir(exist_ok=True)
                for p in (source/directory).glob(name+'.*'):shutil.copyfile(p,output/directory/p.name)
        else:
            ip.write_text(''.join(json.dumps(r)+'\n' for r in exported));changed.append(name)
            images.update(p for r in exported for p in r['frames'])
        export_hashes[name]=sha(ip)
    image_hashes={p:sha(Path(p)) for p in sorted(images)}
    write_json(output/'image-hashes.json',image_hashes)
    gate=all(d['new_bin_count']>=d['old_bin_count'] for d in diagnostics if d['condition'].endswith('hierarchical'))
    summary={'video_count':len(data['videos']),'changed_conditions':changed,'reused_conditions':reused,
             'exact_k':True,'export_deletions':0,'geometry_gate':gate,'diagnostics':diagnostics,
             'coverage_first':coverage_first,
             'input_freeze_sha256':sha(output/'input-freeze.json'),'selection_sha256':selected_sha,
             'qa_input_sha256':export_hashes,'image_hashes_sha256':sha(output/'image-hashes.json'),
             'model':'cc594898','max_side':224 if uses_audio(data) else 768,'temperature':0,'max_new_tokens':16}
    write_json(output/'geometry.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='diagnostics'}),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cache-dir',type=Path,required=True);p.add_argument('--reference-check',action='store_true')
    p.add_argument('--coverage-first',action='store_true')
    a=p.parse_args();run(a.source,a.output,a.cache_dir,a.reference_check,a.coverage_first)

if __name__=='__main__':main()
