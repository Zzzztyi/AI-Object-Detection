import unittest
from vision_runtime import Detection
from target_search import parse_query,scene_targets,prompt_settings,add_text_candidates,display_targets,larger_model_targets

class TargetSearchTests(unittest.TestCase):
    def test_known_aliases(self):
        self.assertEqual(parse_query(' 手机 ').prompt,'mobile phone')
        self.assertEqual(parse_query('Eyeglasses').prompt,'eyeglasses')
        self.assertIn('cell phone',parse_query('phone').aliases)
        self.assertEqual(parse_query('black comb').prompt,'black comb')
        self.assertNotIn('comb',parse_query('black comb').aliases)
    def test_invalid_phrases(self):
        for s in ('','foo, bar','a\nb','中文长句','123'):
            with self.subTest(s=s),self.assertRaises(ValueError):parse_query(s)
    def test_preserve_scene_and_dedup(self):
        q=parse_query('phone');base=[Detection('cell phone',.8,(0,0,40,60)),Detection('book',.9,(50,0,80,60)),Detection('cell phone',.15,(90,90,110,110))]
        scene=scene_targets(base,q);self.assertEqual(len(scene),1)
        detail=[Detection('mobile phone',.99,(1,1,39,59)),Detection('mobile phone',.48,(80,0,120,60)),Detection('mobile phone',.1,(150,150,170,170)),Detection('book',.9,(200,200,240,240))]
        out=add_text_candidates(scene,detail,q)
        self.assertEqual(len(base),3);self.assertEqual(len(scene),1);self.assertEqual(len(out),2)
        self.assertEqual(out[0].detection,base[0]);self.assertEqual(out[1].source,'Text candidate (unconfirmed)')
        self.assertEqual(display_targets(out)[0].label,'Scene: cell phone')
    def test_unknown_query_keeps_native_separate(self):
        q=parse_query('a small red stapler')
        self.assertEqual(scene_targets([Detection('stapler',.9,(1,1,20,20))],q),[])
        profile=prompt_settings(q);self.assertEqual(profile.names,('a small red stapler',));self.assertEqual(profile.confidence,.45)
    def test_larger_model_check_exact_aliases_and_fixed_threshold(self):
        q=parse_query('phone')
        review=[Detection('cell phone',.7,(1,2,30,40)),Detection('mobile phone',.44,(40,40,60,60)),Detection('book',.99,(70,70,90,90))]
        result=larger_model_targets(review,q)
        self.assertEqual(len(review),3)
        self.assertEqual(result[0].detection,review[0])
        self.assertEqual(result[0].source,'Larger-model match (unconfirmed)')
        self.assertEqual(display_targets(result)[0].label,'Larger model: cell phone')
        self.assertEqual(larger_model_targets(review,parse_query('black phone')),[])
    def test_no_target_is_valid_empty_result(self):
        q=parse_query('eyeglasses');self.assertEqual(add_text_candidates([],[],q),[])
if __name__=='__main__':unittest.main()
