import pytest
from scripts.prepare_information_fixed_budget import fixed_budgets


def test_budget_is_frozen_across_conditions_and_questions_before_selection():
    q={'id':'q','video_id':'v','k_realized':2,'frames':['a']*8}
    assert fixed_budgets({'flat':[q],'hier':[dict(q)]},['v'])=={'v':2}
    with pytest.raises(ValueError,match='unmatched'):
        fixed_budgets({'flat':[q],'hier':[{**q,'k_realized':1,'frames':['a']*4}]},['v'])
    with pytest.raises(ValueError,match='membership'):
        fixed_budgets({'flat':[q],'hier':[{**q,'id':'other'}]},['v'])
    with pytest.raises(ValueError):
        fixed_budgets({'flat':[{**q,'answer':0}]},['v'])
