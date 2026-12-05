import pytest
from scripts.probe_information_target_order import target_last, order_prompt


def test_order_control_preserves_pixels_and_timestamps_but_moves_targets_last():
    frames=[{'path':f'{i}.jpg','timestamp':t} for i,t in enumerate((42,47,49,49.5,50.5,51,53,58))]
    case={'context_frames':frames,'target_frames':frames[2:6],'event_time':50}
    result=target_last(case)
    assert result[:4]==[frames[i] for i in (0,1,6,7)]
    assert result[4:]==frames[2:6]
    assert sorted(result,key=lambda f:f['timestamp'])==frames
    prompt=order_prompt(case)
    assert '5=49.00s TARGET' in prompt and '4=58.00s context' in prompt
    assert 'context frames first, then TARGET' in prompt
    assert 'These images are in chronological order' not in prompt


def test_missing_or_duplicate_evidence_is_rejected():
    frames=[{'path':str(i),'timestamp':i} for i in range(8)]
    with pytest.raises(ValueError):
        target_last({'context_frames':frames[:7],'target_frames':frames[2:6]})
    with pytest.raises(ValueError):
        target_last({'context_frames':frames,'target_frames':frames[2:5]+frames[2:3]})
