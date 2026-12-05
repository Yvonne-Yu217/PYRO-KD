import unittest
from src.selection.information_value import select, available_slot, utility, validate_coverage, validate_facts


def candidate(i,t,text='A woman opens the door',importance=3,coverage='none',seconds=3):
    return {'id':str(i),'event_time':t,'estimated_seconds':seconds,
            'facts':[{'text':text,'importance':importance,'coverage':coverage}]}


class InformationValueTests(unittest.TestCase):
    def test_full_interval_must_fit(self):
        self.assertIsNone(available_slot(2,4,[(0,5)],[(0,2)],10))
        self.assertEqual(available_slot(2,3,[(0,6)],[(0,2)],10),2)

    def test_scheduler_never_overlaps_or_exceeds_budget(self):
        cs=[candidate(i,i*1.2,text=f'person {i} walks',seconds=3) for i in range(40)]
        result=select(cs,k=30,duration=60,gaps=[(0,10),(15,60)])
        chosen=result['selected']
        self.assertLessEqual(result['narration_seconds'],12)
        for a,b in zip(chosen,chosen[1:]):
            self.assertLessEqual(a['time']+a['scheduled_seconds'],b['time'])
        for c in chosen:
            self.assertTrue(c['time']+c['scheduled_seconds']<=10 or c['time']>=15)
            self.assertGreaterEqual(c['delay_seconds'],-.5)
            self.assertLessEqual(c['delay_seconds'],3)

    def test_unknown_audio_is_not_redundant(self):
        self.assertEqual(utility(candidate(0,0,coverage='unknown'),[],True),1)
        self.assertEqual(utility(candidate(0,0,coverage='full'),[],True),0)
        self.assertEqual(utility(candidate(0,0,coverage='full'),[],False),1)

    def test_global_repetition_memory_across_bins(self):
        cs=[candidate(0,3),candidate(1,65),candidate(2,70,'A train enters a tunnel')]
        result=select(cs,k=4,duration=120,gaps=[(0,120)],mode='hierarchical')
        self.assertEqual(result['realized_k'],2)
        self.assertEqual(len({r['id'] for r in result['selected']}),2)

    def test_quota_redistributes_infeasible_bin(self):
        cs=[candidate(0,3),candidate(1,65,'A train enters'),candidate(2,75,'Snow falls')]
        result=select(cs,k=4,duration=120,gaps=[(60,120)],mode='hierarchical')
        self.assertEqual(result['realized_k'],2)
        self.assertTrue(all(c['event_time']>60 for c in result['selected']))

    def test_qa_ignores_vad_and_seconds_budget(self):
        cs=[candidate(0,3),candidate(1,5,'Water spills')]
        result=select(cs,k=2,duration=10,gaps=[],qa=True)
        self.assertEqual(result['realized_k'],2)
        self.assertEqual([c['time'] for c in result['selected']],[3,5])

    def test_audio_only_score_does_not_read_visual_facts(self):
        a={'id':'a','event_time':3,'base_score':1,'facts':[]}
        b={'id':'b','event_time':12,'base_score':.5,'facts':[]}
        result=select([a,b],k=1,duration=30,gaps=[(0,30)],base_scores=True)
        self.assertEqual(result['selected'][0]['id'],'a')

    def test_zero_utility_not_forced_to_fill(self):
        result=select([candidate(0,3,coverage='full')],k=5,duration=20,gaps=[(0,20)])
        self.assertEqual(result['realized_k'],0)

    def test_invalid_coverage_rejected(self):
        with self.assertRaises(ValueError): validate_coverage({'coverage':['maybe']},1)
        with self.assertRaises(ValueError): validate_coverage({'coverage':[]},1)

    def test_schema_equivalent_bare_arrays(self):
        facts=[{'text':'A car turns','importance':3}]
        self.assertEqual(validate_facts(facts),validate_facts({'facts':facts}))
        self.assertEqual(validate_coverage(['none'],1),['none'])
        for value in (None,42,'unexpected text',{'facts':['invalid']}):
            with self.assertRaises(ValueError): validate_facts(value)

    def test_measured_duration_changes_feasibility(self):
        c=candidate(0,2)
        c['tts_duration_seconds']=8
        result=select([c],k=1,duration=30,gaps=[(0,5)])
        self.assertEqual(result['realized_k'],0)


if __name__=='__main__': unittest.main()


def test_incremental_novelty_is_exact_for_ties_multiple_facts_and_scheduling():
    import random
    rng = random.Random(7)
    texts = ['a woman opens door', 'a woman closes door', 'rain falls',
             'man carries a blue bag', 'the bag falls', 'a the', 'rain rain falls']
    for trial in range(12):
        cs = [candidate(i, rng.uniform(0, 180), rng.choice(texts),
                        rng.choice([1,2,3]), rng.choice(['none','partial','full','unknown']))
              for i in range(24)]
        for c in cs[::3]:
            c['facts'].append({'text':rng.choice(texts),'importance':2,'coverage':'unknown'})
        cs[3]['error']='explicit_failure'
        for mode in ('flat','hierarchical'):
            for qa in (False,True):
                for penalty in (False,True):
                    kwargs=dict(k=12,duration=180,gaps=[(0,30),(40,180)],mode=mode,
                                qa=qa,audio_penalty=penalty)
                    assert select(cs,**kwargs)==select(cs,**kwargs,cache_novelty=True)


def test_coverage_first_spreads_a_scarce_budget_and_leaves_flat_unchanged():
    cs=[{'id':f'c{i:03d}','event_time':60*i+1,'facts':[{'text':f'unique action {chr(97+i//26)}{chr(97+i%26)}','importance':3}]} for i in range(100)]
    kw=dict(k=10,duration=6000,qa=True,audio_penalty=False)
    h=select(cs,mode='hierarchical',coverage_first=True,**kw)
    assert h['realized_k']==10
    assert [int(c['event_time']//60) for c in h['selected']]==list(range(5,100,10))
    assert select(cs,mode='flat',coverage_first=True,**kw)==select(cs,mode='flat',**kw)
    assert select(cs,mode='hierarchical',coverage_first=True,cache_novelty=True,**kw)==h
    all_bins=select(cs,k=110,duration=6000,qa=True,mode='hierarchical',coverage_first=True)
    assert len({int(c['event_time']//60) for c in all_bins['selected']})==100
