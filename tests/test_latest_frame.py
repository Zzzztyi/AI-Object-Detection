import io
import queue
import threading
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
import numpy as np

from latest_frame import CapturedFrame, LatestFrameReader
import webcam_live
from vision_runtime import Detection

class FakeCapture:
    def __init__(self, opened=True):
        self.opened=opened
        self.feed=queue.Queue()
        self.threads=[]
        self.released=threading.Event()
    def isOpened(self):
        self.threads.append(threading.get_ident())
        return self.opened
    def read(self):
        self.threads.append(threading.get_ident())
        value=self.feed.get()
        if isinstance(value,Exception):raise value
        return (value is not None,value)
    def release(self):
        self.threads.append(threading.get_ident())
        self.released.set()

class LatestFrameTests(unittest.TestCase):
    def test_newest_only_copies_and_owns_device(self):
        cap=FakeCapture();creator=[]
        def factory():
            creator.append(threading.get_ident());return cap
        reader=LatestFrameReader(factory).start()
        try:
            original=np.zeros((3,4,3),np.uint8)
            cap.feed.put(original)
            first=reader.read(0,1)
            self.assertEqual(first.sequence,1)
            original[:]=9
            self.assertFalse(np.any(first.image))
            cap.feed.put(np.full_like(original,2));cap.feed.put(np.full_like(original,3))
            newest=reader.read(2,1)
            self.assertEqual(newest.sequence,3)
            self.assertTrue(np.all(newest.image==3))
            self.assertEqual(reader.read(1,1).sequence,3)
            with self.assertRaises(TimeoutError):reader.read(3,.01)
        finally:
            cap.feed.put(None);self.assertTrue(reader.close())
        self.assertTrue(cap.released.is_set())
        self.assertEqual(set(cap.threads),set(creator))
        self.assertNotEqual(creator[0],threading.get_ident())

    def test_clean_end_and_failure_propagation(self):
        cap=FakeCapture();cap.feed.put(np.zeros((2,2,3),np.uint8));cap.feed.put(None)
        reader=LatestFrameReader(lambda:cap).start()
        self.assertEqual(reader.read(0,1).sequence,1)
        self.assertIsNone(reader.read(1,1));self.assertTrue(reader.close())
        cap=FakeCapture();cap.feed.put(OSError("read failed"))
        reader=LatestFrameReader(lambda:cap).start()
        with self.assertRaisesRegex(RuntimeError,"Camera reader failed"):reader.read(0,1)
        self.assertTrue(reader.close())

    def test_start_failure_releases(self):
        cap=FakeCapture(opened=False);reader=LatestFrameReader(lambda:cap)
        with self.assertRaisesRegex(RuntimeError,"Cannot open source"):reader.start()
        self.assertTrue(reader.close())
        self.assertTrue(cap.released.is_set())

    def test_blocked_read_close_does_not_release_cross_thread(self):
        cap=FakeCapture();entered=threading.Event()
        orig=cap.read
        def blocking():
            entered.set()
            return orig()
        cap.read=blocking
        reader=LatestFrameReader(lambda:cap).start()
        self.assertTrue(entered.wait(1))
        self.assertFalse(reader.close(.01))
        self.assertFalse(cap.released.is_set())
        cap.feed.put(None)
        self.assertTrue(reader.close(1))
        self.assertTrue(cap.released.is_set())

    def test_cli_rejects_video_and_constant_rate_output(self):
        with patch('sys.argv',['webcam_live.py','--latest-frame','--source','2','--max-frames','2','--headless']):
            self.assertTrue(webcam_live.parse_args().latest_frame)
        for extra in [['--source','file.mp4'],['--output','out.mp4']]:
            with patch('sys.argv',['webcam_live.py','--latest-frame',*extra]),redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):
                webcam_live.parse_args()

    def test_live_loop_latest_only_preserves_csv_and_scene_count(self):
        image=np.zeros((100,150,3),np.uint8)
        reader=MagicMock()
        reader.read.side_effect=[CapturedFrame(3,1,image),CapturedFrame(7,2,image)]
        reader.close.return_value=True
        detector=MagicMock()
        detector.detect.return_value=[Detection('mouse',.88,(5,6,20,30))]
        with TemporaryDirectory() as d:
            csvfile=Path(d)/'out.csv'
            with patch('sys.argv',['webcam_live.py','--latest-frame','--headless','--max-frames','2','--csv',str(csvfile)]),patch.object(webcam_live,'LatestFrameReader',return_value=reader),patch.object(webcam_live,'Detector',return_value=detector),redirect_stdout(io.StringIO()) as logs:
                webcam_live.main()
            self.assertEqual([x.args[0] for x in reader.read.call_args_list],[0,3])
            self.assertEqual(detector.detect.call_count,2)
            self.assertIn('skipped 5 delivered frames',logs.getvalue())
            lines=csvfile.read_text().splitlines()
            self.assertEqual(len(lines),3);self.assertTrue(lines[1].startswith('1,mouse,'));self.assertTrue(lines[2].startswith('2,mouse,'))
        reader.close.assert_called_once()

if __name__=='__main__':unittest.main()
