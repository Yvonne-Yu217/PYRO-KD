#!/usr/bin/env python
"""Bind label-free frozen QA questions to selected event frames at matched K.

The baseline input JSONL supplies membership, question and options only. Its
original frame budget is retained for audit. No answer file is accepted.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.generation.qa import build_qa_prompt,reject_labels
from src.utils.media import load_manifest,frame_window,cache_is_complete,cache_is_current
from src.utils.selection import uniform_timestamps


def reference_geometry(question):
    """Match the frozen input, not another QA interface's defaults."""
    count=question['frames_per_moment']
    span=question['window_seconds']
    if count!=4 or span!=2.:
        raise ValueError('this experiment requires the frozen four-frame/two-second QA protocol')
    if len(question['frames'])!=count*question['k_realized']:
        raise ValueError('frozen reference frame count does not match its recorded budget')
    return count,span


def frozen_question_provenance(question):
    """Keep the public question-file bindings required by the long-QA scorer."""
    if question.get('dataset') != 'video-mme':
        return {}
    source = question.get('source_sha256', {})
    fields = ('question_membership', 'subset', 'annotations')
    if any(not isinstance(source.get(k), str) or len(source[k]) != 64 or
           any(c not in '0123456789abcdef' for c in source[k]) for k in fields):
        raise ValueError('missing frozen Video-MME question provenance')
    return {k: source[k] for k in fields}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--questions',type=Path,required=True,help='frozen label-free frame QA input JSONL')
    p.add_argument('--cache-dir',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--conditions',nargs='+',default=['V-flat','V-hierarchical'])
    args=p.parse_args()
    prepared=json.loads((args.root/'prepared.json').read_text())
    if not prepared['qa']: raise ValueError('AD gap-constrained selections must not feed this QA comparison')
    questions=[json.loads(l) for l in args.questions.read_text().splitlines()]
    if len({q['id'] for q in questions})!=len(questions): raise ValueError('duplicate questions')
    for q in questions: reject_labels(q)
    selections=json.loads((args.root/'selection.json').read_text())
    by={(s['condition'],s['video_id']):s for s in selections}
    if {q['video_id'] for q in questions}!={v['video_id'] for v in prepared['videos']}:
        raise ValueError('question/video membership differs')
    outputs={name:[] for name in ['U-matched']+args.conditions}
    for q in questions:
        video=q['video_id']
        frame_count,window=reference_geometry(q)
        chosen={name:by[name,video]['selected'] for name in args.conditions}
        k=min(len(cs) for cs in chosen.values())
        if not k: raise ValueError('zero evidence video retained as explicit export failure: '+video)
        manifest=load_manifest(args.cache_dir/video)
        if not cache_is_current(manifest) or not cache_is_complete(manifest): raise ValueError('stale media')
        for name in outputs:
            times=uniform_timestamps(manifest['media_info']['duration'],k) if name=='U-matched' else sorted(
                c['event_time'] for c in sorted(chosen[name],key=lambda c:(-c['marginal_utility'],c['id']))[:k])
            frames=[f for t in times for f in frame_window(manifest,t,frame_count,window)]
            row={key:q[key] for key in ('id','video_id','question','options','dataset','split') if key in q}
            row.update(frames=[f.path for f in frames],frame_times=[f.timestamp for f in frames],
                       selected_times=times,k_requested=q['k_requested'],k_realized=k,
                       k_shortfall=q['k_requested']-k,selection_condition=name,selector=name,
                       frames_per_moment=frame_count,window_seconds=window,
                       reference_frames=len(q['frames']),duration=manifest['media_info']['duration'],
                       evidence='frames',audio_context='none',
                       protocol_status='exploratory; matched realized budget; no AD gap restriction',
                       source_sha256={**frozen_question_provenance(q), **{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
                                      for p in (args.questions,args.root/'selection.json')}})
            build_qa_prompt(row)
            outputs[name].append(row)
    args.output.mkdir(parents=True,exist_ok=False)
    for name,rows in outputs.items():
        (args.output/(name+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(json.dumps({'conditions':list(outputs),'questions_per_condition':len(questions)}))


if __name__=='__main__': main()
