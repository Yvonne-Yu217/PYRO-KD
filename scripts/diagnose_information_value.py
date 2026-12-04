#!/usr/bin/env python
"""Describe candidate failures, scoring discrimination, coverage and inference cost."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    prepared=json.loads((args.root/'prepared.json').read_text())
    expected={c['id'] for v in prepared['videos'] for c in v['candidates']}
    facts=[json.loads(p.read_text()) for p in (args.root/'facts').glob('*.json')]
    if {c['id'] for c in facts}!=expected or len(facts)!=len(expected):
        raise ValueError('candidate coverage incomplete or duplicated')
    videos=[]
    for v in prepared['videos']:
        rows=[c for c in facts if c['video_id']==v['video_id']]
        valid=[c for c in rows if not c.get('error')]
        fs=[f for c in valid for f in c['facts']]
        videos.append({'video_id':v['video_id'],'candidates':len(rows),'valid':len(valid),
            'errors':dict(Counter(c['error'] for c in rows if c.get('error'))),
            'importance':dict(Counter(f['importance'] for f in fs)),
            'coverage':dict(Counter(f['coverage'] for f in fs))})
    selections=json.loads((args.root/'selection.json').read_text())
    by={(s['condition'],s['video_id']):s for s in selections}
    comparisons=[]
    for a,b in [('AV-flat','V-flat'),('AV-hierarchical','V-hierarchical'),
                ('AV-hierarchical','AV-flat'),('V-hierarchical','V-flat')]:
        for v in prepared['videos']:
            if (a,v['video_id']) not in by: continue
            left={c['id'] for c in by[a,v['video_id']]['selected']}
            right={c['id'] for c in by[b,v['video_id']]['selected']}
            comparisons.append({'a':a,'b':b,'video_id':v['video_id'],'identical':left==right,
                'identical_order':[c['id'] for c in by[a,v['video_id']]['selected']]==
                                  [c['id'] for c in by[b,v['video_id']]['selected']],
                'selected_jaccard':len(left&right)/len(left|right) if left|right else None})
    temporal=[]
    for s in selections:
        times=[c['event_time'] for c in s['selected']]
        temporal.append({'condition':s['condition'],'video_id':s['video_id'],'selected':len(times),
            'occupied_minute_bins':len({int(t//60) for t in times}),
            'event_span_seconds':max(times)-min(times) if times else 0.})
    migration=args.root/'migration.json'
    copied=json.loads(migration.read_text()).get('copied_sha256',{}) if migration.exists() else {}
    costs=defaultdict(lambda:{'requests':0,'errors':0,'output_tokens':0,'model_seconds':0.,'new_requests':0,'new_model_seconds':0.})
    for path in (args.root/'requests').glob('*.json'):
        request=json.loads(path.read_text());ident=request['id'];r=request['result']
        stage=next((s for s in ('visual-description','importance','coverage') if ident.endswith(':'+s)),
                   'caption_shortening' if ident.endswith(':shorten') else 'caption_generation')
        item=costs[stage];item['requests']+=1;item['errors']+=bool(r.get('error'))
        item['output_tokens']+=r.get('new_tokens') or 0;item['model_seconds']+=r.get('latency_s') or 0.
        if str(path.relative_to(args.root)) not in copied:
            item['new_requests']+=1;item['new_model_seconds']+=r.get('latency_s') or 0.
    nonzero=[]
    for c in facts:
        if c.get('error') or not any(f['coverage'] in ('full','partial') for f in c['facts']):
            continue
        nonzero.append({'id':c['id'],'video_id':c['video_id'],'facts':c['facts'],
            'selected_by':[s['condition'] for s in selections if s['video_id']==c['video_id']
                           and any(x['id']==c['id'] for x in s['selected'])]})
    fact_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted((args.root/'facts').glob('*.json'))}
    result={'scope':'candidate diagnostics; scoring proxies and coverage are not independent semantic quality ratings',
        'prepared_sha256':hashlib.sha256((args.root/'prepared.json').read_bytes()).hexdigest(),
        'selection_sha256':hashlib.sha256((args.root/'selection.json').read_bytes()).hexdigest(),
        'fact_files_sha256':fact_hashes,'nonzero_coverage_candidates':nonzero,
        'videos':videos,'selection_comparisons':comparisons,'temporal_coverage':temporal,
        'costs':dict(costs),'cost_scope':'unique persisted requests; excludes model loading, CPU preparation and failed earlier revisions'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'candidates':len(facts),'valid':sum(v['valid'] for v in videos),'costs':dict(costs)},indent=2))


if __name__=='__main__': main()
