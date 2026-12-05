import json
import pytest
from scripts.probe_grounded_minimal import parse_result


def response(**kwargs):
    return {'text': json.dumps({'caption': 'A person carries a cup.', 'evidence_frames': [1, 4], **kwargs})}


def test_minimal_observation_does_not_claim_verified_grounding():
    r = parse_result(response())
    assert r['error'] is None and r['observation']['evidence_frames'] == [1, 4]
    assert 'supported' not in r and 'grounded' not in r
    raw = '```json\n'+response()['text']+'\n```'
    assert parse_result({'text': raw})['error'] is None
    assert parse_result({'text': 'Explanation:\n'+raw})['error']


@pytest.mark.parametrize('positions', [[0], [5], [True], [1, 1], [4, 1], [], '1,4'])
def test_invalid_positions_retain_raw_output(positions):
    raw = response(evidence_frames=positions)
    r = parse_result(raw)
    assert r['error'] and not r['text'] and r['raw_text'] == raw['text']


def test_limits_backend_errors_and_extra_fields_are_not_repaired():
    assert parse_result(response(caption=' '.join(['word']*16)))['error']
    assert parse_result(response(caption=''))['error']
    assert parse_result(response(kind='action'))['error']
    r = parse_result({**response(), 'error': 'hit_token_limit'})
    assert r['error'] == 'hit_token_limit' and not r['text']


def test_uniform_labeled_field_diagnostic_preserves_content_and_constraints():
    from scripts.normalize_grounded_minimal import parse_labeled
    raw = 'caption: "A person carries a cup."\n\nevidence_frames: [1, 4]'
    r = parse_labeled({'text':raw})
    assert not r['error'] and r['text'] == 'A person carries a cup.' and r['raw_text'] == raw
    for bad in [raw+'\nextra: true', 'Explanation\n'+raw, raw.replace('[1, 4]', '[4, 1]'),
                raw.replace('[1, 4]', '[true]'), raw.replace('A person carries a cup.', ' '.join(['word']*16))]:
        r = parse_labeled({'text':bad})
        assert r['error'] and not r['text'] and r['raw_text'] == bad
    assert parse_labeled({'text':raw,'error':'hit_token_limit'})['error']=='hit_token_limit'
