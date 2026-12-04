import unittest
from scripts.report_information_value import paired_contrasts


class ReportingTests(unittest.TestCase):
    def test_movies_are_equally_weighted_and_missing_clips_are_rejected(self):
        rows=[]
        for video,group,left,right in [('a','movie1',1.,0.),('b','movie1',1.,0.),
                                       ('c','movie1',1.,0.),('d','movie2',0.,1.)]:
            for condition,value in [('AV-flat',left),('AV-hierarchical',left),
                                    ('V-flat',right),('AV_v2-shared',right)]:
                rows.append({'video_id':video,'group':group,'condition':condition,'f1':value})
        result=paired_contrasts(rows,{'a','b','c','d'})
        self.assertEqual(result[0]['clusters'],2)
        self.assertEqual(result[0]['mean_diff'],0.)
        with self.assertRaisesRegex(ValueError,'coverage mismatch'):
            paired_contrasts(rows[:-1],{'a','b','c','d'})


if __name__=='__main__':unittest.main()
