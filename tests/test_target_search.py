import unittest
from target_translation import _NAMES,_COLORS,translate_target
from vision_runtime import Detection
from target_search import parse_query,scene_targets,prompt_settings,add_text_candidates,display_targets,larger_model_targets,deep_prompt_settings,add_deep_candidates,deep_supported

class TargetSearchTests(unittest.TestCase):
    def test_known_aliases(self):
        self.assertEqual(parse_query(' 手机 ').prompt,'mobile phone')
        self.assertEqual(parse_query('Eyeglasses').prompt,'eyeglasses')
        for text,prompt in [('计算器','calculator'),('地球仪','globe'),('钥匙','key'),('订书机','stapler'),('平板电脑','tablet'),('笔袋','pencil case')]:
            with self.subTest(text=text):self.assertEqual(parse_query(text).prompt,prompt)
        self.assertIn('cell phone',parse_query('phone').aliases)
        self.assertEqual(parse_query('black comb').prompt,'black comb')
        self.assertNotIn('comb',parse_query('black comb').aliases)
    def test_all_curated_chinese_names_preserve_english_query_semantics(self):
        self.assertGreaterEqual(len(_NAMES),250)
        for zh,en in _NAMES.items():
            with self.subTest(zh=zh):
                q,ref=parse_query(zh),parse_query(en)
                self.assertEqual(q.text,zh)
                self.assertEqual((q.prompt,q.aliases),(ref.prompt,ref.aliases))
                self.assertEqual(prompt_settings(q),prompt_settings(ref))
                self.assertEqual(deep_supported(q),deep_supported(ref))
                if deep_supported(q):self.assertEqual(deep_prompt_settings(q),deep_prompt_settings(ref))

    def test_color_plus_name_never_becomes_unqualified_native_label(self):
        for zh,noun in _NAMES.items():
            for color,english in _COLORS.items():
                expected=' or '.join(f'{english} {part}' for part in noun.split(' or '))
                for separator in ('','的'):
                    with self.subTest(zh=zh,color=color,separator=separator):
                        q=parse_query(color+separator+zh)
                        self.assertEqual(q.prompt,expected)
                        self.assertEqual(q.aliases,frozenset([expected]))
                        self.assertFalse(deep_supported(q))
                        self.assertEqual(scene_targets([Detection(parse_query(zh).prompt,.99,(0,0,40,40))],q),[])
        self.assertEqual(parse_query(' 黑色的梳子 ').prompt,'black hair comb')
        self.assertEqual(parse_query('紅色手機').prompt,'red mobile phone')
        self.assertEqual(parse_query('黑色笔').prompt,'black pen or black pencil')

    def test_unsupported_chinese_is_not_silently_broadened(self):
        for text in ('大号梳子','我的手机','带红条的手机','红色和白色的手机','黑色梳子和橡皮','手机，梳子','手机、眼镜','手机；眼镜','蓝色的不认识的东西','白色','用来写字的工具'):
            with self.subTest(text=text),self.assertRaises(ValueError):parse_query(text)
        self.assertEqual(parse_query('large black comb').prompt,'large black comb')
        self.assertEqual(parse_query('a yellow notebook').prompt,'a yellow notebook')
        self.assertEqual(parse_query('black comb').prompt,'black comb')

    def test_exact_native_taxonomy_aliases_only_for_independent_larger_review(self):
        variants={'trash can':['trash bin/can'],'cutting board':['cutting/chopping board'],
                  'soccer ball':['soccer'],'gloves':['glove'],'grape':['grapes'],
                  'pineapple':['pine apple'],'hair dryer':['hair drier'],
                  'headphones or earphones':['head phone','earphone'],'earphones':['earphone']}
        for query,labels in variants.items():
            with self.subTest(query=query):
                q=parse_query(query)
                self.assertEqual(q.aliases,frozenset([query]))
                self.assertEqual(prompt_settings(q).names,(query,))
                ds=[Detection(label,.8,(1+i*40,2,30+i*40,40)) for i,label in enumerate(labels)]
                self.assertEqual(scene_targets(ds,q),[])
                self.assertEqual([e.detection for e in larger_model_targets(ds,q)],ds)
                self.assertFalse(deep_supported(q))
                self.assertEqual(larger_model_targets(ds,parse_query('black '+query)),[])
        h=Detection('head phone',.9,(2,2,40,40));e=Detection('earphone',.9,(50,2,90,40))
        self.assertEqual(len(larger_model_targets([h,e],parse_query('耳机'))),2)
        self.assertEqual([t.detection for t in larger_model_targets([h,e],parse_query('入耳式耳机'))],[e])
        self.assertEqual([t.detection for t in larger_model_targets([h,e],parse_query('头戴式耳机'))],[h])
        self.assertEqual(parse_query('吹风机').prompt,'hair dryer')
        self.assertEqual(parse_query('垃圾桶').prompt,'trash can')
        self.assertEqual(parse_query('砧板').prompt,'cutting board')
        self.assertEqual(larger_model_targets([Detection('cabinet/shelf',.9,(0,0,30,40))],parse_query('cabinet')),[])
        self.assertEqual(larger_model_targets([Detection('pot/pan',.9,(0,0,30,40))],parse_query('frying pan')),[])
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
    def test_deep_search_is_empty_only_and_excludes_confusers(self):
        q=parse_query('eraser')
        direct=Detection('eraser',.41,(1,2,30,40))
        low=Detection('eraser',.39,(50,2,70,40))
        confuser=Detection('bar of soap',.99,(70,2,90,40))
        profile=deep_prompt_settings(q)
        self.assertEqual(profile.weight,'yoloe-26x-seg.pt')
        self.assertEqual(profile.names[0],'eraser')
        self.assertIn('bar of soap',profile.names)
        self.assertEqual(profile.confidence,.40)
        result=add_deep_candidates([], [direct,low,confuser],q)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0].detection,direct)
        self.assertEqual(result[0].source,'Deep text candidate (unconfirmed)')
        self.assertEqual(display_targets(result)[0].label,'Deep candidate: eraser')
        ordinary=add_text_candidates([], [Detection('eraser',.7,(1,2,30,40))],q)
        self.assertEqual(add_deep_candidates(ordinary,[direct,confuser],q),ordinary)
        self.assertFalse(deep_supported(parse_query('black eraser')))
        self.assertEqual(add_deep_candidates([], [direct],parse_query('black eraser')),[])
        with self.assertRaises(ValueError):deep_prompt_settings(parse_query('black eraser'))

    def test_no_target_is_valid_empty_result(self):
        q=parse_query('eyeglasses');self.assertEqual(add_text_candidates([],[],q),[])
if __name__=='__main__':unittest.main()
