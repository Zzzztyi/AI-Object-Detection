import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock,patch
import numpy as np
import webcam_live
from vision_runtime import Detection,settings,high_accuracy_settings
from benchmark_high_accuracy import score

class HighAccuracyTests(unittest.TestCase):
    def test_frozen_profile_is_optional(self):
        self.assertEqual(settings('everyday').weight,'yolo26s-objv1-150.pt')
        self.assertEqual(settings('everyday').confidence,.35)
        self.assertEqual(high_accuracy_settings().weight,'yolo26l-objv1-150.pt')
        self.assertEqual(high_accuracy_settings().confidence,.45)
        self.assertFalse(high_accuracy_settings().names)

    def run_keys(self,keys,mode='everyday',detail_error=None):
        frame=np.zeros((200,320,3),np.uint8)
        native=Detection('book',.88,(10,20,70,80));extra=Detection('remote',.83,(80,20,130,80))
        base=MagicMock();base.detect.return_value=[native];detail=MagicMock();detail.detect.return_value=[extra]
        if detail_error:detail.detect.side_effect=detail_error
        capture=MagicMock();capture.isOpened.return_value=True;capture.read.return_value=(True,frame)
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)/'scene.csv'
            args=SimpleNamespace(mode=mode,objects=None,confidence=.35,source='video.mp4',device='cpu',smooth=False,latest_frame=False,headless=False,output=None,csv=dest,max_frames=0,capture_dir=Path(tmp),target=None)
            with patch.object(webcam_live,'parse_args',return_value=args),patch.object(webcam_live,'Detector',side_effect=[base,detail]) as factory,patch.object(webcam_live.cv2,'VideoCapture',return_value=capture),patch.object(webcam_live.cv2,'imshow') as show,patch.object(webcam_live.cv2,'waitKey',side_effect=list(map(ord,keys))),patch.object(webcam_live.cv2,'destroyWindow') as close,patch.object(webcam_live.cv2,'destroyAllWindows'):
                webcam_live.main()
            with dest.open(newline="") as handle:rows=list(csv.DictReader(handle))
        self.assertTrue(rows);self.assertTrue(all(r['Object']=='book' for r in rows));capture.release.assert_called_once()
        return factory,base,detail,show,close,frame

    def test_paused_detail_separate_and_closes(self):
        factory,base,detail,show,close,frame=self.run_keys('pdpq')
        self.assertEqual(factory.call_count,2);self.assertEqual(base.detect.call_count,2)
        detail.detect.assert_called_once_with(frame)
        self.assertEqual(factory.call_args.args[0],high_accuracy_settings())
        self.assertIn('AI Vision | Paused-frame larger-model recheck',[c.args[0] for c in show.call_args_list])
        close.assert_called_once_with('AI Vision | Paused-frame larger-model recheck')

    def test_live_d_does_not_load_second_model(self):
        factory,base,detail,show,close,frame=self.run_keys('dq')
        self.assertEqual(factory.call_count,1);detail.detect.assert_not_called();close.assert_not_called()

    def test_other_modes_do_not_load_second_model(self):
        factory,base,detail,show,close,frame=self.run_keys('pdq',mode='coco')
        self.assertEqual(factory.call_count,1);detail.detect.assert_not_called()

    def test_threshold_change_closes_recheck(self):
        factory,base,detail,show,close,frame=self.run_keys('pd+q')
        detail.detect.assert_called_once();close.assert_called_once_with('AI Vision | Paused-frame larger-model recheck')
        self.assertEqual(base.detect.call_count,2)

    def test_failed_detail_preserves_native(self):
        factory,base,detail,show,close,frame=self.run_keys('pdq',detail_error=RuntimeError('model unavailable'))
        detail.detect.assert_called_once();close.assert_not_called()
        self.assertEqual({c.args[0] for c in show.call_args_list},{'AI Vision | Everyday Detection'})

class HighAccuracyScoringTests(unittest.TestCase):
    def test_one_to_one_and_exclusions(self):
        cases=[{'id':1,'verified_negative':False,'truth':[
            {'source_annotation_id':11,'label':'book','box':[0,0,20,20],'audit_excluded':False},
            {'source_annotation_id':12,'label':'book','box':[40,0,60,20],'audit_excluded':True}]},
            {'id':2,'verified_negative':True,'truth':[]}]
        def pred(label,box,confidence=.9):return {'label':label,'box':box,'confidence':confidence}
        raw={'1':{'seconds':.1,'preds':[pred('book',[0,0,20,20]),pred('book',[0,0,20,20],.8),pred('book',[40,0,60,20]),pred('person',[1,1,5,5])]},
             '2':{'seconds':.2,'preds':[pred('book',[0,0,20,20])]}}
        result,matches=score(cases,raw,{'book'})
        self.assertEqual(matches,{11})
        self.assertEqual(result['matched'],1)
        self.assertEqual(result['unmatched_proxy'],2)
        self.assertEqual(result['excluded_reference_overlap'],1)
        self.assertEqual(result['negative_hit_images'],1)
        self.assertAlmostEqual(result['precision_proxy'],1/3)

if __name__=='__main__':unittest.main()
