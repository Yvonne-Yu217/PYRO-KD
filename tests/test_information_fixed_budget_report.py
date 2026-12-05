import copy
import pytest
from scripts.report_information_fixed_budget import compare
from scripts.report_information_long_qa import CONDITIONS


def fixture():
    return {name:{'expected':36,'status_counts':{'valid':36},'rows':[
        {'id':str(i),'video_id':str(i//3),'correct':i%3==0,'status':'valid'} for i in range(36)]}
        for name in CONDITIONS}


def test_two_clustered_contrasts_retain_failures_and_membership():
    old=fixture();new=copy.deepcopy(old)
    new['V-hierarchical']['rows'][0].update(correct=False,status='error')
    r=compare(old,new)
    assert r['family_size']==2 and r['clusters']==12
    assert r['contrasts'][0]['mean_diff']==pytest.approx(-1/36)
    assert r['contrasts'][1]['mean_diff']==0
    assert r['accuracy_after']['V-hierarchical']==11/36
    new['V-hierarchical']['rows'][0]['id']='different'
    with pytest.raises(ValueError,match='membership'):compare(old,new)
