#!/usr/bin/env python
"""CPU-only closeout for the unchanged baseline, with resumable TTS receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def complete(directory,input_path):
    if not directory.exists(): return False
    report=directory/'report.json'
    if not report.exists(): raise ValueError('interrupted output requires inspection: '+str(directory))
    record=json.loads(report.read_text())
    if not record.get('complete') or record['input_sha256']!=sha(input_path):
        raise ValueError('incomplete or changed TTS input: '+str(directory))
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',required=True,type=Path)
    p.add_argument('--root',required=True,type=Path)
    args=p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES']=''
    os.environ['PYRO_OUTPUTS']=str(args.root/'baseline-results')
    os.chdir(args.baseline)
    cfg='configs/experiments/reframed_dev_av_v2.toml'
    subprocess.run([sys.executable,'scripts/run_experiment.py','--config',cfg,'--stage','evaluate-generation',
                    '--set','evaluation.text_metrics=[]'],check=True)
    exp=args.root/'baseline-results/experiments/reframed_dev_av_v2'
    paths=sorted((exp/'generations').glob('*.jsonl'))
    if len(paths)!=10: raise ValueError('expected all ten baseline generation cells')
    summaries=[]
    for source in paths:
        tts=args.root/'baseline-dev-tts'/source.stem
        overlap=args.root/'baseline-dev-overlap'/source.stem
        if not complete(tts,source):
            subprocess.run(['/scratch/yy5919/pyro-tts-env/bin/python','scripts/render_ad_piper.py',
                '--input',str(source),'--voice-dir','/scratch/yy5919/pyro-kd-derived/models/piper-ljspeech-medium',
                '--output-dir',str(tts)],check=True)
        rendered=tts/'rendered.jsonl'
        if not complete(overlap,rendered):
            subprocess.run([sys.executable,'scripts/evaluate_rendered_overlap.py','--input',str(rendered),
                '--cache-dir','/scratch/yy5919/pyro-kd-derived/cache/reframed-pr22-bridge',
                '--output-dir',str(overlap)],check=True)
        report=json.loads((overlap/'report.json').read_text())
        rows=report['videos']
        summaries.append({'run_id':source.stem,'rendered_videos':len(rows),
            'rendered_captions':sum(v['count'] for v in rows),
            'spoken_seconds':sum(v['rendered_seconds_sum'] for v in rows),
            'self_overlap_seconds':sum(v['narration_excess_layer_seconds'] for v in rows),
            'vad_collision_seconds':sum(v['speech_overlap_seconds_sum']['vad'] for v in rows),
            'vad_whisper_collision_seconds':sum(v['speech_overlap_seconds_sum']['union'] for v in rows),
            'scope':'Rendered captions only; combine with fixed-denominator generation coverage.'})
        print(json.dumps(summaries[-1]),flush=True)
    (args.root/'baseline-actual-tts-summary.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__=='__main__': main()
