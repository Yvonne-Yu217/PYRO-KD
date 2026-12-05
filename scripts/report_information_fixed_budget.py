#!/usr/bin/env python3
"""Predeclared two-contrast repeated long-video diagnostic, clustered by video."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.report_information_long_qa import analyze, CONDITIONS
from src.evaluation.stats import paired_bootstrap_diff, holm_adjust
from src.evaluation.significance import wilcoxon_signed_rank


def compare(before, after):
    old,new=analyze(before),analyze(after)
    if set(old['by_video']['U-matched'])!=set(new['by_video']['U-matched']):raise ValueError('changed video membership')
    for name in CONDITIONS:
        a={(r['id'],r['video_id']) for r in before[name]['rows']}
        b={(r['id'],r['video_id']) for r in after[name]['rows']}
        if a!=b:raise ValueError('changed question membership')
    contrasts=[]
    for name in ('V-hierarchical','AV-hierarchical'):
        videos=sorted(new['by_video'][name])
        x=[new['by_video'][name][v] for v in videos];y=[old['by_video'][name][v] for v in videos]
        row={'condition':name,**paired_bootstrap_diff(x,y),**wilcoxon_signed_rank(x,y)}
        if row['p_value'] is None:row['p_value']=1.
        contrasts.append(row)
    for r,p in zip(contrasts,holm_adjust([r['p_value'] for r in contrasts])):r['holm_p']=p
    return {'scope':'Descriptive repeated evaluation of the already exposed twelve-video subset',
            'denominator':36,'clusters':12,'resamples':10000,'seed':0,'family_size':2,
            'accuracy_before':old['accuracy'],'accuracy_after':new['accuracy'],'contrasts':contrasts}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--before',type=Path,required=True)
    p.add_argument('--after',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    sources={};reports=[]
    for root in (a.before,a.after):
        d={}
        for name in CONDITIONS:
            path=root/'qa-evaluation'/(name+'.json');d[name]=json.loads(path.read_text())
            pred=root/'qa-predictions'/(name+'.jsonl')
            if d[name]['input_sha256']!=hashlib.sha256(pred.read_bytes()).hexdigest():raise ValueError('prediction binding')
            sources[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        reports.append(d)
    r=compare(*reports);r['source_sha256']=sources
    a.output.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r['contrasts']))

if __name__=='__main__':main()
