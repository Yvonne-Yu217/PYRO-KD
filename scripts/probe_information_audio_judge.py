#!/usr/bin/env python
"""Synthetic positive/negative controls for the frozen audio judge, without tuning."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.run_information_value import get_backend, coverage_label, COVERAGE_VERSION

CASES = [
    ('literal-full', 'A woman opens the red door.', 'The woman opens the red door.', 'full'),
    ('paraphrase-full', 'Two men stand beside a white car.', 'Two men are standing next to a white car.', 'full'),
    ('attribute-partial', 'A woman opens the red door.', 'A woman opens a door.', 'partial'),
    ('clause-partial', 'A man sits. A dog lies beside him.', 'A man sits.', 'partial'),
    ('unrelated-none', 'A woman opens the red door.', 'Would you like some tea?', 'none'),
    ('command-none', 'A woman opens the red door.', 'Open the red door!', 'none'),
]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config-source',type=Path,required=True,help='completed development prepared.json')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    data=json.loads(args.config_source.read_text())
    if data['qa'] or data['config']['dataset']['subset']!='dev':
        raise ValueError('use the existing development configuration only')
    args.output.mkdir(parents=True,exist_ok=False)
    backend=get_backend(data['config'])
    rows=[]
    for ident,visual,speech,expected in CASES:
        c={'id':'synthetic:'+ident,'audio_evidence':{'speech':[{'start':0.,'end':2.,'text':speech}],'events':[]}}
        error=None
        try:
            observed=coverage_label(backend,args.output,c,visual)
        except (ValueError,KeyError,TypeError) as exc:
            observed=None;error=str(exc)
        rows.append({'id':ident,'visual':visual,'speech':speech,'expected':expected,
                     'observed':observed,'agrees':observed==expected,'error':error,
                     'kind':'model judgment'})
    c={'id':'synthetic:music-unknown','audio_evidence':{'speech':[],'events':[{'time':1.,'label':'Music'}]}}
    observed=coverage_label(backend,args.output,c,'A woman opens the red door.')
    rows.append({'id':'music-unknown','expected':'unknown','observed':observed,
                 'agrees':observed=='unknown','kind':'deterministic evidence gate; no model request'})
    result={'scope':'Seven agent-constructed sanity controls, not dataset labels or a real-audio accuracy estimate',
            'policy':'post-freeze diagnostic only; no changes to the frozen benchmark method',
            'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'coverage_version':COVERAGE_VERSION,
            'config_source_sha256':hashlib.sha256(args.config_source.read_bytes()).hexdigest(),
            'cases':rows,'agreement':sum(r['agrees'] for r in rows),
            'model_controls':len(CASES),'deterministic_controls':1}
    (args.output/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
