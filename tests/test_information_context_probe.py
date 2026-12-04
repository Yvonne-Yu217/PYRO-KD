import pytest
from scripts.probe_information_context import choose_cases, context_frames, frame_instruction


def test_cases_do_not_follow_candidate_quality_or_order():
    videos = [{'video_id':'v','duration':100,'candidates':[
        {'id':'v:b','event_time':26,'error':'failed'},
        {'id':'v:a','event_time':24},
        {'id':'v:c','event_time':76},
        {'id':'v:d','event_time':2}]}]
    rows = choose_cases(videos, regressions=('v:b','v:c'))
    assert [r['id'] for r in rows] == ['v:a','v:b','v:c']
    assert rows[1]['error'] == 'failed'
    assert rows[2]['cohorts'] == ['regression','systematic']
    videos[0]['candidates'].reverse()
    assert choose_cases(videos, regressions=('v:b','v:c')) == rows


def test_context_preserves_target_evidence_and_separates_roles():
    frames = [{'path':f'{i}.jpg','timestamp':i/2} for i in range(240)]
    c = {'id':'v:0','event_time':50,'frames':['98.jpg','99.jpg','101.jpg','102.jpg'],
         'frame_times':[49,49.5,50.5,51]}
    context = context_frames(c,frames)
    assert [f['timestamp'] for f in context] == [42,47,49,49.5,50.5,51,53,58]
    assert set(c['frames']) <= {f['path'] for f in context}
    case = {'context_frames':context,'target_frames':[f for f in frames if f['path'] in c['frames']]}
    prompt = frame_instruction(case,True)
    assert prompt.count(' TARGET') == 4 and prompt.count(' context') == 4
    assert '3=49.00s TARGET' in prompt and '8=58.00s context' in prompt


def test_context_shortfall_is_explicit_instead_of_duplicate_or_distant_frames():
    c = {'id':'v:0','event_time':1,'frames':['0','1','2','3'],'frame_times':[0,.5,1,1.5]}
    frames = [{'path':str(i),'timestamp':i/2} for i in range(30)]
    with pytest.raises(ValueError,match='insufficient surrounding'):
        context_frames(c,frames)
