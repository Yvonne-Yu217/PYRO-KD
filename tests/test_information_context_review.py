import copy
import pytest
from scripts.review_information_context import VARIANTS, summarize, template


def fixture():
    cases = [{'id':f'v{i//2}:{i}', 'video_id':f'v{i//2}', 'cohorts':['systematic'],
              'target_frames':[{'path':'target'}],
              'context_frames':[{'path':'context'}, {'path':'target'}]} for i in range(20)]
    manifest = {'cases':cases}
    results = {'rows':[{'case_id':c['id'], 'variant':v, 'text':'visible action', 'error':None}
                       for c in cases for v in VARIANTS]}
    review = template(manifest, results, {c['id']:{'file':'sheet.jpg'} for c in cases})
    review['reviewer'] = 'test agent'
    for c in review['cases']:
        c['complete'] = True
        c['visible_target_facts'] = [{'id':'action','description':'A visible action',
                                     'evidence_frames':[2]}]
        for r in c['reviews'].values():
            r.update(supported_fact_ids=[], unsupported_assertions=[], missed_visible_events=[],
                     compression_losses=[], notes='Reviewed all target frames.')
    return manifest, results, review


def test_promotion_requires_broad_gain_without_added_unsupported_claims():
    m, r, review = fixture()
    for i in (0, 2, 4):
        review['cases'][i]['reviews']['dense8']['supported_fact_ids'] = ['action']
    result = summarize(m, r, review)['cohorts']['systematic']['comparisons']
    assert result['dense8']['passes_development_gate']
    assert not result['direct8']['passes_development_gate']
    review['cases'][0]['reviews']['dense8']['unsupported_assertions'] = ['Invented action']
    assert not summarize(m, r, review)['cohorts']['systematic']['comparisons']['dense8']['passes_development_gate']


def test_incomplete_review_and_context_only_evidence_cannot_pass():
    m, r, review = fixture()
    partial = copy.deepcopy(review)
    partial['cases'][0]['reviews']['direct4']['missed_visible_events'] = None
    with pytest.raises(ValueError, match='unreviewed field'):
        summarize(m, r, partial)
    review['cases'][0]['visible_target_facts'][0]['evidence_frames'] = [1]
    with pytest.raises(ValueError, match='target-frame evidence'):
        summarize(m, r, review)


def test_regression_gains_do_not_promote_and_all_failures_remain():
    m, r, review = fixture()
    # Three systematic cases also belong to the regression cohort; both are reported.
    for i in (0, 2, 4):
        m['cases'][i]['cohorts'].append('regression')
        review['cases'][i]['reviews']['dense4']['supported_fact_ids'] = ['action']
    # A new failed generation blocks promotion despite those gains.
    ident = m['cases'][5]['id']
    row = next(x for x in r['rows'] if x['case_id']==ident and x['variant']=='dense4')
    row.update(text='', error='over_word_limit')
    review['cases'][5]['reviews']['dense4'].update(text='', generation_error='over_word_limit')
    summary = summarize(m, r, review)
    assert summary['cohorts']['systematic']['case_count'] == 20
    assert summary['cohorts']['systematic']['comparisons']['dense4']['variant_failures'] == 1
    assert not summary['cohorts']['systematic']['comparisons']['dense4']['passes_development_gate']
    assert summary['cohorts']['regression']['comparisons']['dense4']['passes_development_gate'] is None


def test_missing_or_changed_outputs_are_rejected():
    m, r, review = fixture()
    r['rows'].pop()
    with pytest.raises(ValueError, match='result rows'):
        summarize(m, r, review)
    m, r, review = fixture()
    review['cases'][0]['reviews']['direct4']['text'] = 'edited after inference'
    with pytest.raises(ValueError, match='differs from inference'):
        summarize(m, r, review)


def test_order_control_retains_baseline_gate_and_strict_membership():
    m, r, review = fixture()
    variants = ('direct4', 'direct8', 'target_last8')
    r['rows'] = [x for x in r['rows'] if x['variant'] != 'dense8']
    for row in r['rows']:
        if row['variant'] == 'dense4': row['variant'] = 'target_last8'
    for case in review['cases']:
        case['reviews']['target_last8'] = case['reviews'].pop('dense4')
        del case['reviews']['dense8']
    for i in (0, 2, 4):
        review['cases'][i]['reviews']['target_last8']['supported_fact_ids'] = ['action']
    assert summarize(m,r,review,variants)['cohorts']['systematic']['comparisons']['target_last8']['passes_development_gate']
    with pytest.raises(ValueError, match='result rows'):
        summarize(m,r,review)
    review['cases'][0]['reviews']['target_last8']['unsupported_assertions'] = ['Wrong time']
    assert not summarize(m,r,review,variants)['cohorts']['systematic']['comparisons']['target_last8']['passes_development_gate']
