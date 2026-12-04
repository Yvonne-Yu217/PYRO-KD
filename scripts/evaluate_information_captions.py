#!/usr/bin/env python
"""Evaluate valid generated/finalized AD with all planned videos in denominator."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.experiments.config import load_config
from src.experiments.data import load_records
from src.experiments.io import write_json
from src.evaluation.metrics import match_timestamps,temporal_precision_recall_f1
from scripts.report_information_value import paired_contrasts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--bertscore',action='store_true')
    args=p.parse_args()
    cfg=load_config(args.config)
    records={r.video_id:r for r in load_records(cfg)}
    prepared=json.loads((args.root/'prepared.json').read_text())
    videos={v['video_id']:v for v in prepared['videos']}
    planned=json.loads((args.root/'selection.json').read_text())
    predictions=[json.loads(l) for l in args.input.read_text().splitlines()]
    if len({r['id'] for r in predictions})!=len(predictions): raise ValueError('duplicate prediction IDs')
    if len({r.get('prior') for r in predictions})>1: raise ValueError('one prompt prior per evaluation input')
    groups=defaultdict(list)
    for r in predictions: groups[(r['condition'],r['video_id'])].append(r)
    keys={(s['condition'],s['video_id']) for s in planned}
    if set(groups)-keys: raise ValueError('unexpected predictions')
    rows=[]
    pairs=[]
    for s in planned:
        ident=s['video_id'];key=(s['condition'],ident)
        intended={c['id'] for c in s['selected']}
        rs=groups[key]
        for r in rs:
            if r['id'].rsplit(':',2)[0] not in intended: raise ValueError('unexpected selected event')
        valid=[r for r in rs if not r.get('error') and r.get('output','').strip()
               and len(r['output'].split())<=r['word_limit']]
        truth=[r for r in records[ident].ad if r.start<=videos[ident]['duration']+1]
        times=[r['time'] for r in valid]
        matches=match_timestamps(times,[r.start for r in truth],2.)
        for m in matches:
            pairs.append({'condition':key[0],'video_id':ident,'prediction_id':valid[m.prediction_index]['id'],
                          'candidate':valid[m.prediction_index]['output'],'reference':truth[m.ground_truth_index].text})
        rows.append({'condition':key[0],'video_id':ident,'group':records[ident].group,
                     'requested_k':s['requested_k'],'planned_k':s['realized_k'],
                     'valid_captions':len(valid),'invalid_or_unscheduled':s['realized_k']-len(valid),
                     'mean_words':sum(len(r['output'].split()) for r in valid)/len(valid) if valid else None,
                     **temporal_precision_recall_f1(times,[r.start for r in truth],2.)})
    if args.bertscore and pairs:
        from bert_score import score
        scores,signature=score([p['candidate'] for p in pairs],[p['reference'] for p in pairs],
                               lang='en',model_type='roberta-large',return_hash=True,
                               idf=False,rescale_with_baseline=False,use_fast_tokenizer=False)
        for p,f in zip(pairs,scores[2].tolist()): p['bertscore_f1']=f
    else: signature=None
    summary=[]
    for condition in sorted({r['condition'] for r in rows}):
        subset=[r for r in rows if r['condition']==condition]
        ps=[p for p in pairs if p['condition']==condition]
        summary.append({'condition':condition,'videos':len(subset),'valid_captions':sum(r['valid_captions'] for r in subset),
                        'planned_k':sum(r['planned_k'] for r in subset),'requested_k':sum(r['requested_k'] for r in subset),
                        'macro_f1':sum(r['f1'] for r in subset)/len(subset),'text_matched_pairs':len(ps),
                        'conditional_bertscore_f1':sum(p['bertscore_f1'] for p in ps)/len(ps) if ps and signature else None})
    write_json(args.output,{'input_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),
                            'scope':'all planned videos; conditional text scores use one-to-one temporal matches only',
                            'bertscore_signature':signature,'summary':summary,'videos':rows,'text_pairs':pairs,
                            'paired_temporal_contrasts':paired_contrasts(rows,set(videos)),
                            'analysis_role':'P0 final-caption timing is the declared temporal contrast; P1 is descriptive'})
    print(json.dumps(summary,indent=2))


if __name__=='__main__': main()
