import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import webcam_live
import expanded_detection as expanded
from vision_runtime import Detection, Settings, settings


class ExpandedSelectionTests(unittest.TestCase):
    def test_exact_token_spans_and_truncation(self):
        tokenizer = lambda text, **kw: {"input_ids": {"comb": [11], "hairbrush": [12, 13]}[text]}
        self.assertEqual(expanded.token_spans(tokenizer, [101, 11, 5, 12, 13, 5, 102],
                                              ["comb", "hairbrush"]), [[1], [3, 4]])
        with self.assertRaises(ValueError):
            expanded.token_spans(tokenizer, [101, 11, 5, 102], ["comb", "hairbrush"])

    def test_fixed_suppression_does_not_remove_distinct_objects(self):
        comb = Detection("comb", .54, (10, 10, 60, 60))
        wrong = Detection("hairbrush", .43, (10, 10, 60, 60))
        brush = Detection("hairbrush", .51, (100, 10, 150, 60))
        duplicate = Detection("comb", .41, (12, 12, 59, 60))
        low = Detection("stapler", .24, (10, 10, 20, 20))
        result = expanded.suppress_candidates([wrong, brush, duplicate, comb, low], .25, .8)
        self.assertEqual(result, [comb, brush])

    def test_verify_assets_checks_hash_not_only_length(self):
        import hashlib
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"config.json";path.write_bytes(b"abc")
            cfg={"files":{"config.json":{"size":3,"sha256":hashlib.sha256(b"abc").hexdigest()}}}
            self.assertTrue(expanded.validate_assets(Path(d),cfg))
            path.write_bytes(b"abd")
            self.assertFalse(expanded.validate_assets(Path(d),cfg))

    def test_semantic_accept_requires_both_crops_or_direct_score(self):
        cfg = {"direct_thresholds":{"Coin":.5}, "semantic_margin_threshold":.04}
        self.assertTrue(expanded.semantic_accept(cfg,"coin",.5,[-.01,.01]))
        self.assertTrue(expanded.semantic_accept(cfg,"frying pan",.25,[.04,.05]))
        self.assertFalse(expanded.semantic_accept(cfg,"frying pan",.25,[.039,.12]))
        self.assertFalse(expanded.semantic_accept(cfg,"coin",.49,[.06]))
    
    def test_crop_views_clip_to_bounds(self):
        from PIL import Image
        crops=expanded.crop_views(Image.new("RGB",(100,100)),(-2,10,20,50))
        self.assertEqual([x.size for x in crops],[(20,40),(24,52)])
        self.assertEqual(expanded.crop_views(Image.new("RGB",(100,100)),(120,1,130,10)),[])

    def test_scoped_benchmark_one_to_one_and_off_scope(self):
        from benchmark_expanded import scoped_score
        def pred(label,box,score=.9):
            return {"label":label,"box":box,"confidence":score}
        rows=[
            {"id":"a","scope":["Comb"],"refs":[{"target":"Comb","box":[0,0,20,20]}],
             "negative":False,"partial_reference":False,
             "predictions":[pred("comb",[0,0,20,20]),pred("comb",[0,0,20,20],.6),
                            pred("eraser",[30,30,40,40])]},
            {"id":"b","scope":["Comb"],"refs":[],"negative":True,"partial_reference":False,
             "predictions":[pred("comb",[0,0,10,10])]}]
        score=scoped_score(rows)
        self.assertEqual(score["matched"],1)
        self.assertEqual(score["unmatched_proxy"],2)
        self.assertEqual(score["negative_hits"],1)
        self.assertEqual(len(score["out_of_scope_for_manual_review"]),1)

    def test_default_profile_unchanged(self):
        self.assertEqual(settings("everyday"), Settings("yolo26s-objv1-150.pt", confidence=.35))


class ExpandedLiveTests(unittest.TestCase):
    def run_keys(self, keys, *, mode="everyday", extra_error=None):
        frame=np.zeros((160,320,3),np.uint8)
        native=Detection("book",.88,(10,20,70,80))
        extra=Detection("shuttlecock",.5,(80,20,130,80))
        base=MagicMock();base.detect.return_value=[native]
        secondary=MagicMock();secondary.detect.return_value=[extra]
        if extra_error:secondary.detect.side_effect=extra_error
        cap=MagicMock();cap.isOpened.return_value=True;cap.read.return_value=(True,frame)
        with tempfile.TemporaryDirectory()as d:
            path=Path(d)/"scene.csv"
            args=SimpleNamespace(mode=mode,objects=None,confidence=.35,source="video.mp4",
                device="cpu",smooth=False,latest_frame=False,headless=False,output=None,
                csv=path,max_frames=0,capture_dir=Path(d),target=None)
            with patch.object(webcam_live,"parse_args",return_value=args), \
                 patch.object(webcam_live,"Detector",return_value=base), \
                 patch.object(expanded,"ExpandedDetector",return_value=secondary)as factory, \
                 patch.object(expanded,"expanded_settings",return_value=Settings("test",confidence=.25)), \
                 patch.object(webcam_live.cv2,"VideoCapture",return_value=cap), \
                 patch.object(webcam_live.cv2,"waitKey",side_effect=list(map(ord,keys))), \
                 patch.object(webcam_live.cv2,"imshow")as show, \
                 patch.object(webcam_live.cv2,"destroyWindow")as close, \
                 patch.object(webcam_live.cv2,"destroyAllWindows"):
                webcam_live.main()
            with path.open(newline="")as f:rows=list(csv.DictReader(f))
        self.assertTrue(rows)
        self.assertTrue(all(r["Object"]=="book"for r in rows))
        cap.release.assert_called_once()
        return base,secondary,factory,show,close,frame

    def test_only_paused_and_cache_current_frame(self):
        base,secondary,factory,show,close,frame=self.run_keys("epeepq")
        factory.assert_called_once_with("cpu")
        secondary.detect.assert_called_once_with(frame)
        self.assertIn("AI Vision | Paused-frame extra categories",[x.args[0]for x in show.call_args_list])
        self.assertIn("AI Vision | Paused-frame extra categories",[x.args[0]for x in close.call_args_list])
        self.assertEqual(base.detect.call_count,3)

    def test_failure_does_not_change_original_scene(self):
        base,secondary,factory,show,close,frame=self.run_keys("peq",extra_error=RuntimeError("unavailable"))
        secondary.detect.assert_called_once()
        self.assertEqual({x.args[0]for x in show.call_args_list},{"AI Vision | Everyday Detection"})

    def test_other_modes_never_load_optional_model(self):
        base,secondary,factory,show,close,frame=self.run_keys("peq",mode="coco")
        factory.assert_not_called();secondary.detect.assert_not_called()


if __name__=="__main__":
    unittest.main()
