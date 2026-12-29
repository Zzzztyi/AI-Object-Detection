import json,tempfile,unittest,io
from contextlib import redirect_stderr
from unittest.mock import patch
import webcam_live
from pathlib import Path
from live_metrics import LiveMetrics,write_metrics
class LiveMetricsTests(unittest.TestCase):
    def report(self,m,latest=False,skipped=0):
        return m.report(source_kind='camera' if latest else 'recorded_video',latest_frame=latest,skipped=skipped,
                        model_weight='test.pt',requested_device='cpu',resolved_device='cpu',confidence=.35,smoothing=False,max_frames=3)
    def test_deterministic_warm_summary_separate_processing_and_wall(self):
        m=LiveMetrics(1)
        m.record(0.,.5,.4,None,640,480)
        m.record(.5,1.,.3,None,640,480)
        m.record(1.,1.25,.2,None,320,240)
        r=self.report(m)
        self.assertEqual(r['frames']['analyzed'],3)
        self.assertEqual(r['frames']['warm_analyzed'],2)
        self.assertEqual(r['warm_frames']['processing_ms']['p50'],250)
        self.assertAlmostEqual(r['warm_frames']['analyzed_fps_wall'],2/.75,places=3)
        self.assertEqual(r['warm_frames']['processing_fps'],4.)
        self.assertIsNone(r['warm_frames']['capture_read_to_inference_result_ms'])
        self.assertIsNone(r['frames']['skipped_delivered'])
        self.assertEqual(len(r['frames']['source_sizes']),2)
    def test_latest_age_and_skipped_counts(self):
        m=LiveMetrics(0)
        m.record(0.,.2,.15,170,640,480)
        m.record(.2,.4,.16,200,640,480)
        r=self.report(m,True,4)
        self.assertEqual(r['frames']['skipped_delivered'],4)
        self.assertEqual(r['warm_frames']['capture_read_to_inference_result_ms']['p50'],185)
    def test_insufficient_warm_samples_and_empty_all(self):
        m=LiveMetrics(5)
        with self.assertRaises(ValueError):self.report(m)
        m.record(0.,.2,.15,None,640,480)
        r=self.report(m)
        self.assertEqual(r['warm_frames']['count'],0)
        self.assertIsNone(r['warm_frames']['analyzed_fps_wall'])
    def test_invalid_timing_and_age_scope(self):
        m=LiveMetrics(0)
        with self.assertRaises(ValueError):m.record(1.,0.,.1,None,640,480)
        with self.assertRaises(ValueError):m.record(0.,1.,.1,-1,640,480)
        m.record(0.,1.,.1,None,640,480)
        with self.assertRaises(ValueError):m.record(.9,1.2,.1,None,640,480)
        with self.assertRaises(ValueError):self.report(m,True)
    def test_json_no_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'nested/report.json'
            write_metrics(p,{'frames':2})
            self.assertEqual(json.loads(p.read_text()),{'frames':2})
            with self.assertRaises(FileExistsError):write_metrics(p,{'frames':99})
            self.assertEqual(json.loads(p.read_text()),{'frames':2})
    def test_cli_requires_explicit_headless_bounded_camera_benchmark(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'report.json'
            valid=['webcam_live.py','--headless','--source','0','--max-frames','120','--benchmark-json',str(path)]
            with patch('sys.argv',valid):
                args=webcam_live.parse_args()
                self.assertEqual(args.benchmark_warmup,5);self.assertEqual(args.benchmark_json,path)
            bad=[['--benchmark-json',str(path)],['--headless','--benchmark-json',str(path)],
                valid[1:]+['--output','capture.mp4'],valid[1:]+['--csv','out.csv'],
                valid[1:]+['--find','phone'],valid[1:]+['--benchmark-warmup','120'],
                valid[1:]+['--benchmark-warmup','-1'],['--headless','--source','video.mp4','--benchmark-json',str(path.with_suffix('.txt'))],
                ['--headless','--source','video.mp4','--benchmark-warmup','3']]
            for flags in bad:
                with self.subTest(flags=flags),patch('sys.argv',['webcam_live.py',*flags]),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                    webcam_live.parse_args()
            path.write_text('existing')
            with patch('sys.argv',valid),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):webcam_live.parse_args()
            self.assertEqual(path.read_text(),'existing')

if __name__=='__main__':unittest.main()
