import unittest
from unittest.mock import MagicMock,patch
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import webcam_live
from vision_runtime import Detection
from target_search import parse_query

class LiveTargetTests(unittest.TestCase):
    def test_cli_validates_target_mode(self):
        with patch('sys.argv',['webcam_live.py','--find','手机','--source','recording.mp4']):
            a=webcam_live.parse_args();self.assertEqual(a.target.prompt,'mobile phone')
        with patch('sys.argv',['webcam_live.py','--mode','coco','--find','手机']),self.assertRaises(SystemExit):webcam_live.parse_args()
        with patch('sys.argv',['webcam_live.py','--deep-search']),self.assertRaises(SystemExit):webcam_live.parse_args()

    def test_current_frame_overlay_does_not_change_detections(self):
        q=parse_query('手机');box=Detection('cell phone',.8,(15,20,55,65));ds=[box]
        base=np.zeros((100,120,3),np.uint8)
        output=webcam_live.target_overlay(base.copy(),ds,q)
        self.assertEqual(ds,[box]);self.assertTrue(np.any(output!=base))
        # Empty current frame must not keep the previous box; only the status line remains.
        empty=webcam_live.target_overlay(base.copy(),[],q)
        self.assertFalse(np.any(empty[18:70,12:60]))
    def test_higher_detail_overlay_uses_fixed_threshold_and_exact_aliases(self):
        q=parse_query('手机');base=np.zeros((100,120,3),np.uint8)
        low=Detection('cell phone',.44,(15,20,55,65))
        high=Detection('cell phone',.45,(15,20,55,65))
        region=(slice(18,70),slice(12,60))
        self.assertFalse(np.any(webcam_live.target_overlay(base.copy(),[low],q,detail=True)[region]))
        self.assertTrue(np.any(webcam_live.target_overlay(base.copy(),[high],q,detail=True)[region]))
        self.assertFalse(np.any(webcam_live.target_overlay(base.copy(),[high],parse_query('black phone'),detail=True)[region]))

    def test_paused_check_only_and_close_on_resume(self):
        frame=np.zeros((120,160,3),np.uint8);target=parse_query('mobile phone');native=Detection('cell phone',.8,(10,15,50,60));extra=Detection('mobile phone',.6,(90,10,125,45))
        args=SimpleNamespace(mode='everyday',objects=None,confidence=.35,source='video.mp4',device='cpu',smooth=False,latest_frame=False,headless=False,output=None,csv=None,max_frames=0,capture_dir=Path('runs/captures'),target=target)
        capture=MagicMock();capture.isOpened.return_value=True;capture.read.side_effect=[(True,frame),(True,frame),(False,None)]
        base=MagicMock();base.detect.return_value=[native];text=MagicMock();text.detect.return_value=[extra]
        with patch.object(webcam_live,'parse_args',return_value=args),patch.object(webcam_live,'Detector',side_effect=[base,text]) as factory,patch.object(webcam_live.cv2,'VideoCapture',return_value=capture),patch.object(webcam_live.cv2,'imshow') as show,patch.object(webcam_live.cv2,'waitKey',side_effect=[ord('p'),ord('f'),ord('p'),ord('q')]),patch.object(webcam_live.cv2,'destroyWindow') as close,patch.object(webcam_live.cv2,'destroyAllWindows'):
            webcam_live.main()
        self.assertEqual(factory.call_count,2);self.assertEqual(base.detect.call_count,2);text.detect.assert_called_once();self.assertIs(text.detect.call_args.args[0],frame)
        self.assertIn('AI Vision | Paused-frame target check',[c.args[0] for c in show.call_args_list]);close.assert_called_once_with('AI Vision | Paused-frame target check');capture.release.assert_called_once()
    def test_deep_model_is_lazy_and_empty_only(self):
        frame=np.zeros((120,160,3),np.uint8)
        native=Detection('cell phone',.8,(10,15,50,60))
        extra=Detection('mobile phone',.6,(90,10,125,45))
        args=SimpleNamespace(mode='everyday',objects=None,confidence=.35,source='video.mp4',device='cpu',smooth=False,latest_frame=False,headless=False,output=None,csv=None,max_frames=0,capture_dir=Path('runs/captures'),target=parse_query('mobile phone'),deep_search=True)
        for case in ('nonempty','empty','deep_error'):
            with self.subTest(case=case):
                capture=MagicMock();capture.isOpened.return_value=True
                capture.read.side_effect=[(True,frame),(True,frame),(False,None)]
                base=MagicMock();base.detect.return_value=[native] if case=='nonempty' else []
                text=MagicMock();text.detect.return_value=[]
                deep=MagicMock();deep.detect.return_value=[extra]
                if case=='deep_error':deep.detect.side_effect=RuntimeError('no model')
                with patch.object(webcam_live,'parse_args',return_value=args),patch.object(webcam_live,'Detector',side_effect=[base,text,deep]) as factory,patch.object(webcam_live.cv2,'VideoCapture',return_value=capture),patch.object(webcam_live.cv2,'imshow') as show,patch.object(webcam_live.cv2,'waitKey',side_effect=[ord('p'),ord('f'),ord('p'),ord('q')]),patch.object(webcam_live.cv2,'destroyWindow') as close,patch.object(webcam_live.cv2,'destroyAllWindows'):
                    webcam_live.main()
                text.detect.assert_called_once()
                if case=='nonempty':
                    self.assertEqual(factory.call_count,2);deep.detect.assert_not_called()
                else:
                    self.assertEqual(factory.call_count,3);deep.detect.assert_called_once()
                    self.assertEqual(factory.call_args_list[-1].args[0].weight,'yoloe-26x-seg.pt')
                self.assertEqual(base.detect.call_count,2)
                self.assertIn('AI Vision | Paused-frame target check',[c.args[0] for c in show.call_args_list])
    def test_repeated_pause_review_inference_is_bounded_to_current_frame(self):
        frame=np.zeros((120,160,3),np.uint8)
        native=Detection('mobile phone',.8,(15,20,55,65))
        args=SimpleNamespace(mode='everyday',objects=None,confidence=.35,source='video.mp4',device='cpu',smooth=False,latest_frame=False,headless=False,output=None,csv=None,max_frames=0,capture_dir=Path('runs/captures'),target=parse_query('mobile phone'),deep_search=True)
        capture=MagicMock();capture.isOpened.return_value=True
        # Identical pixels in subsequent video frames are still distinct capture moments.
        capture.read.side_effect=[(True,frame),(True,frame.copy()),(True,frame.copy()),(False,None)]
        base=MagicMock();base.detect.return_value=[]
        text=MagicMock();text.detect.return_value=[]
        deep=MagicMock();deep.detect.return_value=[native]
        detail=MagicMock();detail.detect.return_value=[native]
        keys=[ord(k) for k in ('p','f','f','d','d','f','p','p','f','f','d','p','q')]
        with patch.object(webcam_live,'parse_args',return_value=args),patch.object(webcam_live,'Detector',side_effect=[base,text,deep,detail]),patch.object(webcam_live.cv2,'VideoCapture',return_value=capture),patch.object(webcam_live.cv2,'imshow'),patch.object(webcam_live.cv2,'waitKey',side_effect=keys),patch.object(webcam_live.cv2,'destroyWindow'),patch.object(webcam_live.cv2,'destroyAllWindows'):
            webcam_live.main()
        self.assertEqual(base.detect.call_count,3)
        self.assertEqual(text.detect.call_count,2)
        self.assertEqual(deep.detect.call_count,2)
        self.assertEqual(detail.detect.call_count,2)
        self.assertIs(text.detect.call_args_list[0].args[0],frame)
        self.assertIsNot(text.detect.call_args_list[1].args[0],frame)

    def test_cached_fixed_text_does_not_keep_stale_scene_after_threshold_change(self):
        frame=np.zeros((120,160,3),np.uint8)
        native=Detection('mobile phone',.8,(15,20,55,65))
        args=SimpleNamespace(mode='everyday',objects=None,confidence=.35,source='video.mp4',device='cpu',smooth=False,latest_frame=False,headless=False,output=None,csv=None,max_frames=0,capture_dir=Path('runs/captures'),target=parse_query('mobile phone'),deep_search=True)
        capture=MagicMock();capture.isOpened.return_value=True
        capture.read.side_effect=[(True,frame),(True,frame),(False,None)]
        base=MagicMock();base.detect.side_effect=[[],[native],[]]
        text=MagicMock();text.detect.return_value=[]
        deep=MagicMock();deep.detect.return_value=[]
        keys=[ord(k) for k in ('p','f','+','f','p','q')]
        with patch.object(webcam_live,'parse_args',return_value=args),patch.object(webcam_live,'Detector',side_effect=[base,text,deep]),patch.object(webcam_live.cv2,'VideoCapture',return_value=capture),patch.object(webcam_live.cv2,'imshow'),patch.object(webcam_live.cv2,'waitKey',side_effect=keys),patch.object(webcam_live.cv2,'destroyWindow'),patch.object(webcam_live.cv2,'destroyAllWindows'):
            with patch.object(webcam_live,'display_targets',wraps=webcam_live.display_targets) as display:
                webcam_live.main()
        self.assertEqual(base.detect.call_count,3)
        text.detect.assert_called_once();deep.detect.assert_called_once()
        self.assertEqual(display.call_args_list[0].args[0],[])
        self.assertEqual(display.call_args_list[1].args[0][0].detection,native)

    def test_failed_paused_text_review_retries_then_caches_success(self):
        frame=np.zeros((120,160,3),np.uint8)
        args=SimpleNamespace(mode='everyday',objects=None,confidence=.35,source='video.mp4',device='cpu',smooth=False,latest_frame=False,headless=False,output=None,csv=None,max_frames=0,capture_dir=Path('runs/captures'),target=parse_query('mobile phone'),deep_search=True)
        capture=MagicMock();capture.isOpened.return_value=True
        capture.read.side_effect=[(True,frame),(True,frame),(False,None)]
        base=MagicMock();base.detect.return_value=[]
        text=MagicMock();text.detect.side_effect=[RuntimeError('failed once'),[]]
        deep=MagicMock();deep.detect.return_value=[]
        keys=[ord(k) for k in ('p','f','f','f','p','q')]
        with patch.object(webcam_live,'parse_args',return_value=args),patch.object(webcam_live,'Detector',side_effect=[base,text,deep]),patch.object(webcam_live.cv2,'VideoCapture',return_value=capture),patch.object(webcam_live.cv2,'imshow'),patch.object(webcam_live.cv2,'waitKey',side_effect=keys),patch.object(webcam_live.cv2,'destroyWindow'),patch.object(webcam_live.cv2,'destroyAllWindows'):
            webcam_live.main()
        self.assertEqual(text.detect.call_count,2);deep.detect.assert_called_once()

if __name__=='__main__':unittest.main()
