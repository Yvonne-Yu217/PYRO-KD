#!/usr/bin/env python
"""Bind final caption/TTS artifacts and export aggregate exploratory AD evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True,help='directory containing downloaded test-v5-* folders')
    p.add_argument('--prefix',default='test-v5')
    p.add_argument('--expected-videos',type=int,default=30)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    sources={}

    def read(relative,jsonl=False):
        path=args.root/relative
        raw=path.read_bytes();sources[relative]=hashlib.sha256(raw).hexdigest()
        return [json.loads(l) for l in raw.decode().splitlines()] if jsonl else json.loads(raw)

    analysis=args.prefix+'-analysis'
    placement=read(analysis+'/report.json')
    diagnostics=read(analysis+'/diagnostics.json')
    coverage=placement['coverage']
    if coverage['expected_candidates']!=coverage['processed_candidates']:
        raise ValueError('incomplete candidate coverage')
    summary,per_video,contrasts=[],[],{}
    text_signatures={}
    for prior in ('P0','P1'):
        folder=args.prefix+'-final-'+prior
        final=read(folder+'/final.jsonl',True)
        tts=read(folder+'/report.json')['videos']
        captions=read(analysis+'/captions-'+prior+'.json')
        text_path=analysis+'/captions-'+prior+'-bertscore.json'
        text_metrics=read(text_path) if (args.root/text_path).exists() else None
        if text_metrics is not None:
            if (text_metrics['input_sha256']!=captions['input_sha256'] or
                text_metrics['paired_temporal_contrasts']!=captions['paired_temporal_contrasts']):
                raise ValueError('text metric source/temporal analysis changed')
            text_signatures[prior]=text_metrics['bertscore_signature']
        if captions['input_sha256']!=sources[folder+'/final.jsonl']:
            raise ValueError('caption score bound to another final output')
        if len({r['id'] for r in final})!=len(final):
            raise ValueError('duplicate final caption')
        if len(tts)!=len({(r['condition'],r['video_id']) for r in tts}):
            raise ValueError('duplicate condition/video TTS report')
        if sum(r['valid_captions'] for r in captions['summary'])!=len(final):
            raise ValueError('valid-caption count mismatch')
        contrasts[prior]=captions['paired_temporal_contrasts']
        for row in captions['summary']:
            if text_metrics is not None:
                text_row=next(r for r in text_metrics['summary'] if r['condition']==row['condition'])
                if {k:v for k,v in row.items() if k!='conditional_bertscore_f1'}!={k:v for k,v in text_row.items() if k!='conditional_bertscore_f1'}:
                    raise ValueError('conditional text sample or caption count changed')
                row=text_row
            ts=[r for r in tts if r['condition']==row['condition']]
            vs=[r for r in captions['videos'] if r['condition']==row['condition']]
            if len(ts)!=args.expected_videos or row['videos']!=args.expected_videos:
                raise ValueError('frozen video denominator mismatch')
            if {r['video_id'] for r in ts}!={r['video_id'] for r in vs}:
                raise ValueError('TTS/placement video membership mismatch')
            if sum(r['realized_k'] for r in ts)!=row['valid_captions']:
                raise ValueError('retained TTS count mismatch')
            summary.append({**row,'prior':prior,
                'speech_seconds':sum(r['rendered_seconds_sum'] for r in ts),
                'self_overlap_seconds':sum(r['narration_excess_layer_seconds'] for r in ts),
                'detected_speech_collision_seconds':sum(r['speech_overlap_seconds_timeline']['union'] for r in ts),
                'rejected':sum(len(r['rejected']) for r in ts)})
            for v in vs:
                t=next(r for r in ts if r['video_id']==v['video_id'])
                per_video.append({**{k:v.get(k) for k in ('condition','video_id','group','f1','precision','recall','valid_captions','requested_k')},
                    'prior':prior,'planned_k':t['planned_k'],'realized_k':t['realized_k'],
                    'speech_seconds':t['rendered_seconds_sum'],
                    'self_overlap_seconds':t['narration_excess_layer_seconds'],
                    'detected_speech_collision_seconds':t['speech_overlap_seconds_timeline']['union']})
    result={'scope':'Frozen exploratory REFRAMED evaluation; historical outcomes known',
            'summary':summary,'coverage':coverage,'paired_contrasts':contrasts,
            'costs':diagnostics['costs'],'cost_scope':diagnostics['cost_scope'],
            'bertscore_signatures':text_signatures,
            'source_sha256':sources,'human_quality_ratings':'pending'}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'reframed-test-summary.json').write_text(json.dumps(result,indent=2)+'\n')
    with (args.output/'reframed-test-per-video.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(per_video[0]));writer.writeheader();writer.writerows(per_video)
    print(json.dumps({'conditions_per_prior':len(summary)//2,'videos':args.expected_videos,
                      'candidate_coverage':coverage,'source_files':len(sources)}))


if __name__=='__main__':main()
