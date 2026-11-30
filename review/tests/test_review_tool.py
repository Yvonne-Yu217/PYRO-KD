import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('review_tool',ROOT/'review_tool.py')
tool=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)
sys.modules["review_tool"] = tool
espec=importlib.util.spec_from_file_location("export_hpc_inputs", ROOT/"export_hpc_inputs.py")
exporter=importlib.util.module_from_spec(espec)
espec.loader.exec_module(exporter)


def clips():
    return [{'clip_id':f'clip-{m}-{c}','movie_id':f'movie-{m}'} for m in range(10) for c in range(3)]


def rating(item_id, preference='X'):
    return {'item_id':item_id,'completed':True,'preference':preference,'evidence':'At 00:04 the action matches.',
            'independent':True, **{v:{**{c:4 for c in tool.CRITERIA},**{c:'No' for c in tool.COLLISIONS}} for v in ('X','Y')}}


class ReviewTests(unittest.TestCase):
    def test_balanced_reproducible_assignment(self):
        rows=tool.plan(clips(),12)
        self.assertEqual(rows,tool.plan(clips(),12))
        self.assertNotEqual(rows,tool.plan(clips(),13))
        self.assertEqual(len(rows),60)
        for name in tool.TEAM:
            assigned=[r for r in rows if name in r['reviewers']]
            self.assertEqual(len(assigned),24)
            for contrast in tool.CONTRASTS:
                self.assertEqual(sum(r['contrast']==contrast for r in assigned),8)
        for row in rows:
            self.assertEqual(len(set(row['reviewers'])),2)
            self.assertNotEqual(row['X'],row['Y'])
        for m in range(10):
            for contrast in tool.CONTRASTS:
                self.assertEqual(sum(r['movie_id']==f'movie-{m}' and r['contrast']==contrast for r in rows),2)
        for contrast,(a,_) in tool.CONTRASTS.items():
            self.assertEqual(sum(r['contrast']==contrast and r['X']==a for r in rows),10)

    def test_no_repeated_clips_and_exact_pair_quotas(self):
        from collections import Counter
        import itertools
        for seed in [20261123, *range(20)]:
            rows = tool.plan(clips(), seed)
            for name in tool.TEAM:
                selected = [r for r in rows if name in r['reviewers']]
                self.assertEqual(len(selected), 24)
                self.assertEqual(len({r['clip_id'] for r in selected}), 24)
                self.assertEqual(Counter(r['contrast'] for r in selected),
                                 {c: 8 for c in tool.CONTRASTS})
            counts = Counter((r['contrast'], tuple(r['reviewers'])) for r in rows)
            for c in tool.CONTRASTS:
                for pair in itertools.combinations(tool.TEAM, 2):
                    self.assertEqual(counts[c, pair], 2)

    def test_reject_duplicate_or_incomplete_membership(self):
        with self.assertRaises(ValueError): tool.plan(clips()[:-1],0)
        c=clips();c[1]['clip_id']=c[0]['clip_id']
        with self.assertRaises(ValueError): tool.plan(c,0)

    def test_complete_package_blinding_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); media=d/'source.mp4';media.write_bytes(b'fixture-video')
            records=clips()
            for c in records:
                c.update(original='source.mp4', variants={v:'source.mp4' for pair in tool.CONTRASTS.values() for v in pair})
            tool.dump(d/'clips.json',{'clips':records})
            tool.dump(d/'membership.json',{'test':{'video_ids':[c['clip_id'] for c in records]}})
            result=tool.prepare(d/'clips.json',d/'out','test-study',3,d/'membership.json')
            self.assertEqual(result['ratings_expected'],120)
            key_path=d/'out/coordinator-only/study-key.json'; key=tool.load(key_path)
            exports=[]
            for name in tool.TEAM:
                folder=d/'out/reviewers'/name
                p=tool.load(folder/'review-package.json')
                self.assertEqual(len(p['items']),24)
                self.assertFalse((folder/'study-key.json').exists())
                self.assertFalse((folder/'demo').exists())
                text=json.dumps(p)
                for label in ['AV_P0','A_cue_P0','movie_id','clip_id','contrast']:
                    self.assertNotIn(label,text)
                self.assertEqual(len({v for item in p['items'] for v in item['media'].values()}), 72)
                self.assertNotIn(tool.digest(media), text)
                for item in p['items']:
                    for path in item['media'].values(): self.assertTrue((folder/path).is_file())
                export={k:p[k] for k in ['schema_version','study_id','package_id','reviewer','demo']}
                export['ratings']=[rating(i['id']) for i in p['items']]
                path=d/f'{name}.json';tool.dump(path,export);exports.append(path)
            summary=tool.summarize(key_path,exports,d/'summary.json')
            self.assertEqual(summary['completed_reviews'],120)
            self.assertEqual(summary['missing_completed'],[])
            self.assertTrue(all(c['raw_agreement']==1 for c in summary['contrasts'].values()))
            with self.assertRaises(ValueError): tool.summarize(key_path,exports+[exports[0]],d/'duplicate.json')
            bad=tool.load(exports[0]);bad['demo']=True;tool.dump(d/'practice.json',bad)
            with self.assertRaises(ValueError): tool.summarize(key_path,[d/'practice.json'],d/'bad.json')
            bad['demo']=False;bad['ratings'][0]['completed']=False;tool.dump(d/'draft.json',bad)
            partial=tool.summarize(key_path,[d/'draft.json'],d/'partial.json')
            self.assertEqual(partial['completed_reviews'],23)
            self.assertEqual(len(partial['missing_completed']),97)
            bad['ratings'][1]=rating(bad['ratings'][1]['item_id'],'Cannot assess')
            bad['ratings'][1].pop('X');bad['ratings'][1].pop('Y');tool.dump(d/'cant.json',bad)
            tool.summarize(key_path,[d/'cant.json'],d/'cant-summary.json')

    def test_hpc_export_checks_receipts_and_speed(self):
        with tempfile.TemporaryDirectory() as td:
            d=Path(td); cache=d/'cache';tts=d/'tts';media=d/'source.mp4';media.write_bytes(b'media')
            ids=tool.load(ROOT.parent/'configs/reframed_splits.json')['test']['video_ids']
            sources={};results=[]
            for ident in ids:
                folder=cache/ident;folder.mkdir(parents=True)
                tool.dump(folder/'manifest.json',{'source':str(media)})
                sources[str(folder/'manifest.json')]=tool.digest(folder/'manifest.json')
            labels=sorted({v for pair in tool.CONTRASTS.values() for v in pair})
            for label in labels:
                selector,prior=label.rsplit('_',1);run='run-'+label
                folder=tts/run/'rendered';folder.mkdir(parents=True)
                wav=folder/'line.wav';wav.write_bytes(b'wave')
                row={'id':label+'-1','video_id':ids[0],'time':2,'tts_audio':str(wav),
                     'tts_audio_sha256':tool.digest(wav),'tts_playback_speed':1.0}
                rendered=folder/'rendered.jsonl';rendered.write_text(json.dumps(row)+'\n')
                sources[str(rendered)]=tool.digest(rendered)
                results.append({'selector':selector,'prior':prior,'model':'qwen','timeline':True,'run_id':run,'coverage':{'valid':1}})
            tool.dump(d/'report.json',{'sources':sources,'results':results})
            exporter.export(cache,tts,d/'export.json',d/'report.json')
            data=tool.load(d/'export.json')
            self.assertEqual(len(data['clips']),30)
            self.assertEqual(data['clips'][0]['narrations']['AV_P0'][0]['playback_speed'],1.2)
            self.assertEqual(data['clips'][1]['narrations']['AV_P0'],[])
            wav.write_bytes(b'changed')
            with self.assertRaises(ValueError):exporter.export(cache,tts,d/'bad.json',d/'report.json')

    def test_rating_validation(self):
        r=rating('a');tool.validate_rating(r)
        r['X']['accuracy']=True
        with self.assertRaises(ValueError):tool.validate_rating(r)
        r=rating('a');r['independent']=False
        with self.assertRaises(ValueError):tool.validate_rating(r)
        r=rating('a','Cannot assess');r['evidence']='  '
        with self.assertRaises(ValueError):tool.validate_rating(r)

class ScoreAnalysisTests(unittest.TestCase):
    """Synthetic ratings only; none of these are study results."""

    def setUp(self):
        self.rows = tool.plan(clips(), 5)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = Path(self.tmp.name)
        tool.dump(self.d/'key.json', {'study_id':'s', 'packages':{n:n for n in tool.TEAM}, 'items':self.rows})
        self.runs = 0

    def summarize(self, score, preference=None, change=None, final_incomplete=False):
        """score(row, method, criterion) -> 1..5, keyed by the method behind X or Y."""
        self.runs += 1
        paths = []
        for name in tool.TEAM:
            ratings = []
            for row in (r for r in self.rows if name in r['reviewers']):
                record = rating(row['id'], preference(row) if preference else 'Tie')
                for slot in ('X', 'Y'):
                    for criterion in tool.CRITERIA:
                        record[slot][criterion] = score(row, row[slot], criterion)
                record = change(name, row, record) if change else record
                if record is not None:
                    ratings.append(record)
            path = self.d/f'{self.runs}-{name}.json'
            tool.dump(path, {'schema_version':1, 'study_id':'s', 'package_id':name, 'reviewer':name,
                             'demo':False, 'ratings':ratings})
            paths.append(path)
        return tool.summarize(self.d/'key.json', paths, self.d/f'{self.runs}-summary.json', final_incomplete)

    @staticmethod
    def first_is_better(row, method, criterion):
        if criterion != 'accuracy':
            return 3
        return 5 if method == tool.CONTRASTS[row['contrast']][0] else 3

    def test_differences_follow_the_method_not_the_x_y_slot(self):
        result = self.summarize(self.first_is_better,
                                preference=lambda row: 'X' if row['X'] == tool.CONTRASTS[row['contrast']][0] else 'Y')
        analysis = result['score_analysis']
        self.assertEqual((analysis['status'], analysis['family_size'], analysis['unit']), ('complete', 12, 'movie'))
        for contrast, (a, b) in tool.CONTRASTS.items():
            block = analysis['contrasts'][contrast]
            self.assertEqual((block['items_used'], block['items_excluded'], block['movies_used']), (20, 0, 10))
            accuracy = block['criteria']['accuracy']
            self.assertEqual(accuracy['method_means'], {a: 5.0, b: 3.0})
            self.assertEqual((accuracy['mean_difference'], accuracy['ci_low'], accuracy['ci_high']), (2.0, 2.0, 2.0))
            self.assertEqual((accuracy['movies_favoring_first'], accuracy['movies_favoring_second']), (10, 0))
            self.assertEqual(accuracy['p_value'], 2/1024)
            # Three of twelve declared tests are computable; the other nine still count in Holm.
            self.assertAlmostEqual(accuracy['holm_p_value'], 12*2/1024)
            clarity = block['criteria']['clarity_timing']
            self.assertEqual((clarity['mean_difference'], clarity['p_value'], clarity['holm_p_value']), (0.0, None, None))
            self.assertEqual(block['net_preference']['mean_difference'], 1.0)
            for method in (a, b):
                self.assertEqual(block['overlap_flags'][method]['dialogue_overlap'], {'Yes':0, 'No':40, 'Uncertain':0})

    def test_swapping_scores_flips_the_effect(self):
        swapped = self.summarize(lambda row, method, c: 8 - self.first_is_better(row, method, c) if c == 'accuracy' else 3)
        block = swapped['score_analysis']['contrasts']['visual']['criteria']['accuracy']
        self.assertEqual((block['mean_difference'], block['movies_favoring_second']), (-2.0, 10))

    def test_scores_are_withheld_until_collection_ends(self):
        def drop_one(name, row, record):
            return None if name in row['reviewers'] and row['id'] == self.rows[0]['id'] and name == row['reviewers'][0] else record
        partial = self.summarize(self.first_is_better, change=drop_one)
        self.assertEqual(partial['score_analysis'], {'version': tool.ANALYSIS_VERSION,
                                                     'status': 'withheld_until_collection_ends'})
        self.assertEqual(partial['completed_reviews'], 119)
        closed = self.summarize(self.first_is_better, change=drop_one, final_incomplete=True)['score_analysis']
        self.assertEqual(closed['status'], 'closed_incomplete')
        block = closed['contrasts'][self.rows[0]['contrast']]
        self.assertEqual((block['items_used'], block['items_excluded']), (19, 1))

    def test_cannot_assess_removes_the_whole_item(self):
        target = self.rows[0]
        def cannot(name, row, record):
            if row['id'] == target['id'] and name == row['reviewers'][0]:
                record.update(preference='Cannot assess'); record.pop('X'); record.pop('Y')
            return record
        analysis = self.summarize(self.first_is_better, change=cannot)['score_analysis']
        self.assertEqual(analysis['status'], 'complete')
        block = analysis['contrasts'][target['contrast']]
        self.assertEqual((block['items_used'], block['items_excluded']), (19, 1))

    def test_movies_weigh_equally_when_one_loses_an_item(self):
        # Only movie-0 differs (+4). It keeps one of its two visual items, and still counts as one movie in ten.
        visual = [r for r in self.rows if r['contrast'] == 'visual' and r['movie_id'] == 'movie-0']
        def score(row, method, criterion):
            first = method == tool.CONTRASTS[row['contrast']][0]
            return (5 if first else 1) if row['movie_id'] == 'movie-0' else 3
        def cannot(name, row, record):
            if row['id'] == visual[0]['id']:
                record.update(preference='Cannot assess'); record.pop('X'); record.pop('Y')
            return record
        block = self.summarize(score, change=cannot)['score_analysis']['contrasts']['visual']
        self.assertEqual((block['items_used'], block['movies_used']), (19, 10))
        self.assertAlmostEqual(block['criteria']['accuracy']['mean_difference'], 0.4)

    def test_no_usable_items_gives_unavailable_values(self):
        def cannot(name, row, record):
            record.update(preference='Cannot assess'); record.pop('X'); record.pop('Y')
            return record
        analysis = self.summarize(self.first_is_better, change=cannot)['score_analysis']
        block = analysis['contrasts']['prompt']
        self.assertEqual(block['items_used'], 0)
        for entry in block['criteria'].values():
            self.assertEqual((entry['mean_difference'], entry['p_value'], entry['holm_p_value']), (None, None, None))
        self.assertIsNone(block['net_preference']['mean_difference'])

    def test_signed_rank_p_is_exact_with_ties_and_zeros(self):
        self.assertIsNone(tool.signed_rank_p([0.0, 0.0]))
        self.assertEqual(tool.signed_rank_p([1, 2, 3, 4, 5]), 2/32)
        self.assertEqual(tool.signed_rank_p([1, 1, 1, 0]), 2/8)
        self.assertEqual(tool.signed_rank_p([1, -1]), 1.0)
        # Ranks of magnitudes 1,1,2 are 1.5,1.5,3: only all-positive and all-negative are as extreme.
        self.assertEqual(tool.signed_rank_p([0.5, 0.5, 1.0]), 2/8)


if __name__=='__main__':unittest.main()
