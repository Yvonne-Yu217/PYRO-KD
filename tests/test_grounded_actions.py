import json
import pytest
from scripts.probe_grounded_actions import parse_result


def action():
    return {'kind': 'action', 'actor': 'a person', 'action': 'puts', 'object': 'a cup',
            'before': 'cup held above box', 'after': 'cup inside box',
            'evidence_frames': [1, 4], 'caption': 'A person places a cup in a box.'}


def test_action_is_not_mistaken_for_verified_ground_truth():
    r = parse_result({'text': json.dumps(action())})
    assert r['error'] is None and r['observation']['evidence_frames'] == [1, 4]
    assert 'grounded' not in r and 'supported' not in r


@pytest.mark.parametrize('positions', [[0, 4], [1, 5], [True, 4], [1, 1], [4, 1], [1], [], '1,4'])
def test_invalid_or_insufficient_evidence_is_retained_as_failure(positions):
    value = action(); value['evidence_frames'] = positions
    raw = json.dumps(value); r = parse_result({'text': raw})
    assert r['error'] and r['raw_text'] == raw and r['text'] == ''


def test_state_requires_no_claimed_change():
    value = action(); value.update(kind='state', action='none', before='cup on table',
                                  after='cup on table', evidence_frames=[2], caption='A cup rests on the table.')
    assert parse_result({'text': json.dumps(value)})['error'] is None
    value['after'] = 'cup inside box'
    assert parse_result({'text': json.dumps(value)})['error']


def test_failures_and_word_limits_are_not_repaired():
    value = action(); value['caption'] = ' '.join(['word']*16)
    assert parse_result({'text': json.dumps(value)})['error']


def test_fence_compatibility_is_explicit_and_does_not_repair_content():
    plain = json.dumps(action()); fenced = '```json\n'+plain+'\n```'
    assert parse_result({'text': fenced})['error']
    compatible = parse_result({'text': fenced}, allow_json_fence=True)
    assert compatible['error'] is None and compatible['raw_text'] == fenced
    assert compatible['text'] == action()['caption']
    assert parse_result({'text': 'Here is JSON:\n'+fenced}, allow_json_fence=True)['error']
    value = action(); value['evidence_frames'] = [1,5]
    assert parse_result({'text': '```json\n'+json.dumps(value)+'\n```'}, allow_json_fence=True)['error']
    assert parse_result({'text': fenced, 'error': 'hit_token_limit'}, allow_json_fence=True)['error']
    assert parse_result({'text': '{bad json'})['error']
    r = parse_result({'text': json.dumps(action()), 'error': 'hit_token_limit'})
    assert r['error'] == 'hit_token_limit' and not r['text']
    value = action(); value['extra'] = 'ignored evidence'
    assert parse_result({'text': json.dumps(value)})['error']
