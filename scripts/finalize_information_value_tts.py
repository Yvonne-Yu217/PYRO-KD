#!/usr/bin/env python
"""Verify rendered WAV bindings, reschedule measured 1.2x speech, retain failures.

Input is render_ad_piper.py's rendered.jsonl. This stage changes playback times
only; event frames and captions never change. It cannot improve semantic scores.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.evaluation.speech_overlap import accelerate_rendered_audio,evaluate_intervals
from src.experiments.io import write_json
from src.selection.information_value import available_slot
from src.utils.audio_features import load_current_features, resolve_audio_path
from src.utils.media import load_manifest, cache_is_current


def speech_sources(prepared):
    """Use the same validated VAD and Whisper tracks as baseline evaluation."""
    cache_root=Path(prepared['config']['paths']['cache_root'])
    sources={}
    for video in prepared['videos']:
        cache=cache_root/video['video_id']
        hashes={name:hashlib.sha256((cache/name).read_bytes()).hexdigest()
                for name in ('manifest.json','audio_features.json','speech_features.json')}
        if any(video['cache_hashes'].get(name)!=value for name,value in hashes.items()):
            raise ValueError('speech evaluation source changed since preparation')
        manifest=load_manifest(cache)
        if not cache_is_current(manifest): raise ValueError('stale media cache')
        vad,reason=load_current_features(cache,manifest)
        if vad is None: raise ValueError(reason)
        speech=json.loads((cache/'speech_features.json').read_text())
        provenance=speech['provenance']
        if (not speech['complete'] or
            provenance['audio_sha256']!=hashlib.sha256(resolve_audio_path(manifest,cache).read_bytes()).hexdigest() or
            provenance['vad_config_hash']!=vad['config_hash'] or provenance['speech']!=vad['speech'] or
            vad['speech']!=video['speech']):
            raise ValueError('stale Whisper speech gates or waveform')
        sources[video['video_id']]={'words':[(w['start'],w['end']) for w in speech['words']],
                                    'sha256':hashes}
    return sources


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--rendered',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--prior',choices=['P0','P1'],default='P0')
    args=p.parse_args()
    prepared=json.loads((args.root/'prepared.json').read_text())
    if prepared['qa']: raise ValueError('QA has no AD speech scheduling')
    sources=speech_sources(prepared)
    videos={v['video_id']:v for v in prepared['videos']}
    intended=[json.loads(l) for l in (args.root/f'generations-{args.prior}.jsonl').read_text().splitlines()]
    rendered=[json.loads(l) for l in args.rendered.read_text().splitlines()]
    by_id={r['id']:r for r in rendered}
    if len(by_id)!=len(rendered): raise ValueError('duplicate rendered IDs')
    args.output.mkdir(parents=True,exist_ok=False)
    groups=defaultdict(list)
    for row in intended: groups[(row['condition'],row['video_id'])].append(row)
    report=[]
    final=[]
    # Include every expected condition/video, even when it selected no captions.
    for selected in json.loads((args.root/'selection.json').read_text()):
        key=(selected['condition'],selected['video_id'])
        v=videos[key[1]]
        occupied=[]
        emitted=[]
        rejected=[]
        for row in sorted(groups[key],key=lambda r:(-r['marginal_utility'],r['id'])):
            rendered_row=by_id.get(row['id'])
            if row.get('error') or rendered_row is None:
                rejected.append({'id':row['id'],'reason':row.get('error') or 'tts_missing'})
                continue
            if rendered_row['output'] != row['output'] or rendered_row.get('tts_playback_speed')!=1.0:
                raise ValueError('rendered text or speed mismatch')
            if hashlib.sha256(row['output'].encode()).hexdigest()!=rendered_row['tts_text_sha256']:
                raise ValueError('text binding mismatch')
            if hashlib.sha256(Path(rendered_row['tts_audio']).read_bytes()).hexdigest()!=rendered_row['tts_audio_sha256']:
                raise ValueError('waveform binding mismatch')
            target=args.output/(hashlib.sha256(row['id'].encode()).hexdigest()+'.wav')
            seconds=accelerate_rendered_audio(rendered_row['tts_audio'],target)
            start=available_slot(row['event_time'],seconds,v['gaps'],occupied,v['duration'])
            if start is None or sum(b-a for a,b in occupied)+seconds > .2*v['duration']+1e-8:
                rejected.append({'id':row['id'],'reason':'measured_tts_infeasible','seconds':seconds})
                continue
            occupied.append((start,start+seconds))
            emitted.append({'id':row['id'],'start':start,'duration':seconds})
            final.append({**row,'planned_time':row['time'],'time':start,'tts_audio':str(target),
                          'tts_playback_speed':1.2,'tts_duration_seconds':seconds,
                          'tts_audio_sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
        metrics=evaluate_intervals(emitted,v['speech'],sources[key[1]]['words'],v['duration'])
        report.append({'condition':key[0],'video_id':key[1], 'requested_k':selected['requested_k'],
                       'planned_k':selected['realized_k'],'realized_k':len(emitted),
                       'rejected':rejected,'word_alignment':'whisper',
                       'source_sha256':sources[key[1]]['sha256'],**metrics})
    (args.output/'final.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in final))
    write_json(args.output/'report.json',{'input_sha256':hashlib.sha256(args.rendered.read_bytes()).hexdigest(),
               'scope':'Measured VAD/Whisper collision and self-overlap; all planned clips retained', 'videos':report})
    print(json.dumps({'planned':len(intended),'rendered':len(rendered),'scheduled':len(final)}))


if __name__=='__main__': main()
