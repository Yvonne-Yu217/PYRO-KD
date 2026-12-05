import pytest
from scripts.verify_information_qa_collection import verify_scores


def test_video_mme_domains_are_bound_without_changing_scores():
    base = {'accuracy':1., 'rows':[{'id':'v-1','video_id':'v','correct':True}]}
    report = {'accuracy':1., 'rows':[{**base['rows'][0],'domain':'science'}]}
    verify_scores(report, base, {'v':'science'})
    with pytest.raises(AssertionError):
        verify_scores(report, base, {'v':'sports'})
    report['rows'][0]['correct'] = False
    with pytest.raises(AssertionError):
        verify_scores(report, base, {'v':'science'})


def test_other_datasets_still_require_exact_rows():
    base = {'accuracy':1., 'rows':[{'id':'v','video_id':'v','correct':True}]}
    verify_scores(base, base)
    with pytest.raises(AssertionError):
        verify_scores({'accuracy':1., 'rows':[{**base['rows'][0],'unexpected':1}]},base)
