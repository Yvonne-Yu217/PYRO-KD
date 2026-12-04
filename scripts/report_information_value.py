#!/usr/bin/env python
"""Fixed-denominator coverage and movie-clustered exploratory placement analysis."""
import argparse
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.stats import paired_bootstrap_diff,holm_adjust
from src.evaluation.significance import wilcoxon_signed_rank
from src.experiments.io import write_json


def paired_contrasts(placement,expected):
    conditions=sorted({r['condition'] for r in placement})
    for name in conditions:
        ids=[r['video_id'] for r in placement if r['condition']==name]
        if len(ids)!=len(set(ids)) or set(ids)!=set(expected): raise ValueError('paired coverage mismatch')
    pairs=[('AV-flat','V-flat'),('AV-hierarchical','AV-flat'),('AV-flat','AV_v2-shared')]
    by={(r['condition'],r['video_id']):r for r in placement}
    contrasts=[]
    for a,b in pairs:
        if a not in conditions or b not in conditions: continue
        groups=defaultdict(list)
        for ident in sorted(expected):
            left,right=by[a,ident],by[b,ident]
            groups[left['group'] or ident].append((left['f1'],right['f1']))
        x=[sum(p[0] for p in pairs)/len(pairs) for pairs in groups.values()]
        y=[sum(p[1] for p in pairs)/len(pairs) for pairs in groups.values()]
        contrast={'a':a,'b':b,'metric':'temporal_f1','estimand':'equal-weight movie mean',
                  'clusters':len(groups),**paired_bootstrap_diff(x,y),**wilcoxon_signed_rank(x,y)}
        if contrast['p_value'] is None: contrast['p_value']=1.0
        contrasts.append(contrast)
    for row,pvalue in zip(contrasts,holm_adjust([r['p_value'] for r in contrasts])):
        row['holm_p']=pvalue
    return contrasts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    prepared=json.loads((args.root/'prepared.json').read_text())
    selections=json.loads((args.root/'selection.json').read_text())
    placement=json.loads((args.root/'placement.json').read_text())
    expected={v['video_id'] for v in prepared['videos']}
    conditions=sorted({r['condition'] for r in selections})
    for name in conditions:
        for source in (selections,placement):
            ids=[r['video_id'] for r in source if r['condition']==name]
            if len(ids)!=len(set(ids)) or set(ids)!=expected: raise ValueError('coverage mismatch')
    facts=[json.loads(p.read_text()) for p in (args.root/'facts').glob('*.json')]
    summary=[]
    for name in conditions:
        rows=[r for r in placement if r['condition']==name]
        srows=[r for r in selections if r['condition']==name]
        summary.append({'condition':name,'videos':len(rows),'selected':sum(r['realized_k'] for r in rows),
                        'requested_k':sum(r['requested_k'] for r in rows),
                        'macro_f1':sum(r['f1'] for r in rows)/len(rows),
                        'macro_precision':sum(r['precision'] for r in rows)/len(rows),
                        'macro_recall':sum(r['recall'] for r in rows)/len(rows),
                        'mean_absolute_delay':sum(abs(c['delay_seconds']) for r in srows for c in r['selected'])/max(1,sum(r['realized_k'] for r in srows))})
    contrasts=paired_contrasts(placement,expected)
    report={'scope':'exploratory, test-informed method; development results do not establish heldout improvement',
            'analysis_role':'descriptive pre-generation timing','human_review':'pending','primary_semantic_claim':'not established by temporal placement metrics',
            'coverage':{'expected_candidates':sum(len(v['candidates']) for v in prepared['videos']),
                        'processed_candidates':len(facts),'candidate_errors':dict(Counter(r['error'] for r in facts if r.get('error')))},
            'summary':summary,'contrasts':contrasts,
            'ablation_alias':'V-flat equals AV-no-coverage by construction; no duplicate hypothesis test is performed'}
    args.output.mkdir(parents=True,exist_ok=True)
    write_json(args.output/'report.json',report)
    with (args.output/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    lines=['# Information-value AD experiment','',report['scope'],'',
           '| Condition | Videos | Selected / K | Temporal F1 | Precision | Recall |',
           '|---|---:|---:|---:|---:|---:|']
    for r in summary:
        lines.append(f"| {r['condition']} | {r['videos']} | {r['selected']} / {r['requested_k']} | {r['macro_f1']:.3f} | {r['macro_precision']:.3f} | {r['macro_recall']:.3f} |")
    lines+=['','These metrics measure timing agreement, not visual importance or narration quality.',
            'V-flat and AV-no-coverage share the same implementation and outputs.',
            'Independent human grounding, importance and redundancy judgments remain pending.']
    (args.output/'report.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
