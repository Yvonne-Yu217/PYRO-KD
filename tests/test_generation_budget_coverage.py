"""Budget failures count in compliance, without leaking into quality metrics."""
import csv
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.experiments.generation_stage import (
    budget_compliance, evaluate_generation, generations_path, moments_path, _ad_inputs,
)
from src.experiments.matrix import core_generation_runs
from src.experiments.report import generation_table


def test_budget_known_flags_exclude_truncated_and_incomplete_decodes():
    rows = [
        {'output':'A tree.', 'over_budget':False},
        {'output':'Too many words.', 'over_budget':True, 'error':'word_budget: generated output exceeds the declared limit'},
        {'output':'Partial', 'over_budget':False, 'hit_token_limit':True},
        {'output':'Partial', 'over_budget':True, 'error':'hit_token_limit: max_new_tokens=128'},
        {'output':'', 'over_budget':False, 'error':'generate: failed'},
        {'output':'Legacy without a flag.'},
        {'output':'Bad flag.', 'over_budget':0},
    ]
    result = budget_compliance(rows, missing_count=2)
    assert result == {'n_known':2,'n_over_budget':1,'n_unknown_generated':5,
                      'n_missing':2,'known_fraction':2/9,'rate':.5}
    assert budget_compliance([],3)['rate'] is None
    assert budget_compliance([],3)['known_fraction'] == 0


def test_flagged_failure_counts_but_f1_and_text_remain_valid_only(tmp_path):
    cfg={'matrix':{'selectors':['U'],'priors':['P0'],'models':['m']},
         'models':{'m':{'backend':'echo'}},'selection':{'tolerance_seconds':.1},
         'evaluation':{'resamples':10,'text_metrics':[]}}
    run=core_generation_runs(cfg)[0]
    records=[SimpleNamespace(video_id='v',ad=[SimpleNamespace(start=1.,text='Tree reference'),
                                            SimpleNamespace(start=2.,text='Other reference')]),
             SimpleNamespace(video_id='missing_video',ad=[])]
    from src.utils.media import _source_fingerprint
    source = tmp_path / 'source.mp4'; source.write_bytes(b'synthetic media')
    frame = tmp_path / 'frame.jpg'; frame.write_bytes(b'synthetic frame')
    template = {'selector':'U', 'time':1., 'frames':[str(frame)], 'frame_times':[1.],
                'word_limit':3, 'media_fingerprint':_source_fingerprint(source)}
    moments=[{**template,'id':f'm{i}','video_id':'v','time':2. if i == 1 else 1.}
             for i in range(6)] + [{**template,'id':'absent','video_id':'missing_video'}]
    path=moments_path(tmp_path,run.selection);path.parent.mkdir(parents=True)
    path.write_text(''.join(json.dumps(row)+'\n' for row in moments))
    base={'video_id':'v','time':1.,'word_limit':3}
    rows=[
        {**base,'id':'m0','output':'Old error', 'error':'word_budget: prior attempt','over_budget':True},
        {**base,'id':'m0','output':'A tree.','over_budget':False},
        {**base,'id':'m1','time':2.,'output':'A description exceeding the budget.',
         'over_budget':True,'error':'word_budget: generated output exceeds the declared limit'},
        {**base,'id':'m2','output':'Cut off', 'hit_token_limit':True},
        {**base,'id':'m3','output':'', 'error':'generate: failed'},
        {**base,'id':'m4','output':'', 'error':'legacy missing budget flag'},
    ]
    inputs = _ad_inputs(cfg, run, tmp_path, records)
    for row in rows:
        row['input_fingerprint'] = inputs[row['id']][2]
    output=generations_path(tmp_path,run);output.parent.mkdir(parents=True)
    output.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    seen=[]
    def score(generated,references):
        seen.extend(zip(generated,references));return [1.] * len(generated)
    context=SimpleNamespace(duration=10.,audio_features={'speech':[]})
    with patch('src.experiments.generation_stage.load_context',return_value=(context,{})), \
         patch('src.experiments.generation_stage.ground_truth',side_effect=lambda r,*a:([x.start for x in r.ad],{})):
        report=evaluate_generation(cfg,run,records,tmp_path,scorers={'test':(score,None)})
    first,missing=report['videos']
    assert first['n_ok']==1 and first['n_error']==4
    assert first['precision']==1. and first['recall']==.5
    assert seen==[('A tree.','Tree reference')]
    assert first['over_budget_rate']==.5
    assert first['budget_compliance']['n_unknown_generated']==3
    assert first['missing_ids']==['m5']
    assert missing['over_budget_rate'] is None
    # No valid description: the overlap estimate is unavailable and stays out of the mean.
    assert first['overlap_seconds']==0. and missing['overlap_seconds'] is None
    assert report['overlap_seconds']['n']==1
    assert missing['budget_compliance']['n_missing']==1
    assert report['over_budget_rate']['mean']==.5
    assert report['budget_compliance']['n_known']==2
    assert report['budget_compliance']['n_over_budget']==1
    assert report['budget_compliance']['n_missing']==2
    assert report['budget_compliance']['known_fraction']==2/7
    # The CSV consumer supports both corrected and historical evaluator records.
    generation_table([report],tmp_path/'new')
    row=next(csv.DictReader((tmp_path/'new/generation_matrix.csv').open()))
    assert row['budget_known']=='2' and row['budget_missing']=='2'
    historical={k:v for k,v in report.items() if k!='budget_compliance'}
    generation_table([historical],tmp_path/'old')
    row=next(csv.DictReader((tmp_path/'old/generation_matrix.csv').open()))
    assert row['budget_known']==''


@pytest.mark.parametrize('rows', [
    [],
    [{'output':'', 'error':'generate: failed'}],
    [{'output':'Too many words here.', 'over_budget':True, 'error':'word_budget: over the limit'}],
], ids=['never_generated', 'backend_failure', 'over_budget'])
def test_overlap_is_unavailable_without_any_valid_description(tmp_path, rows):
    cfg={'matrix':{'selectors':['U'],'priors':['P0'],'models':['m']},
         'models':{'m':{'backend':'echo'}},'evaluation':{'resamples':10,'text_metrics':[]}}
    run=core_generation_runs(cfg)[0]
    moment={'id':'m0','video_id':'v','time':1.,'word_limit':3}
    rows=[{**moment,**row} for row in rows]
    context=SimpleNamespace(duration=10.,audio_features={'speech':[[0.,10.]]})
    with patch('src.experiments.generation_stage._ad_inputs',return_value={'m0':(moment,None,None)}), \
         patch('src.experiments.generation_stage._current_generation_rows',return_value=rows), \
         patch('src.experiments.generation_stage.load_context',return_value=(context,{})), \
         patch('src.experiments.generation_stage.ground_truth',return_value=([],[])):
        report=evaluate_generation(cfg,run,[SimpleNamespace(video_id='v',ad=[])],tmp_path,scorers={})
    assert report['videos'][0]['overlap_seconds'] is None
    assert report['overlap_seconds']=={'n':0,'mean':None,'ci_low':None,'ci_high':None}
    generation_table([report],tmp_path/'table')
    row=next(csv.DictReader((tmp_path/'table/generation_matrix.csv').open()))
    assert row['overlap_s']=='n/a'
