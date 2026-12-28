import unittest
from unittest.mock import Mock
from vision_runtime import Detection,settings
from snapshot_cache import SnapshotCache,snapshot_key

class SnapshotCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache=SnapshotCache();self.model=object();self.profile=settings('everyday')
        self.detection=Detection('book',.8,(1,2,3,4))

    def key(self,content=b'one',source='Upload an image',profile=None,confidence=.35,device=None,model=None):
        return snapshot_key(content,source,profile or self.profile,confidence,device,model or self.model)

    def test_same_current_frame_reuses_result_and_list_is_fresh(self):
        infer=Mock(return_value=[self.detection]);a=self.cache.detect(self.key(),infer);a.clear()
        self.assertEqual(self.cache.detect(self.key(),infer),[self.detection]);infer.assert_called_once()

    def test_every_inference_input_invalidates(self):
        infer=Mock(return_value=[self.detection]);base=self.key()
        variants=[self.key(content=b'two'),self.key(source='Camera snapshot'),self.key(profile=settings('coco')),self.key(confidence=.45),self.key(device='cpu'),self.key(model=object())]
        for other in variants:
            self.cache.detect(base,infer);self.cache.detect(other,infer)
        self.assertEqual(infer.call_count,12)
        self.assertNotEqual(base.content_sha256,b'one')

    def test_clear_and_empty_result(self):
        infer=Mock(return_value=[]);self.assertEqual(self.cache.detect(self.key(),infer),[])
        self.assertEqual(self.cache.detect(self.key(),infer),[]);infer.assert_called_once()
        self.cache.clear();self.cache.detect(self.key(),infer);self.assertEqual(infer.call_count,2)

    def test_inference_error_never_reuses_stale_result(self):
        infer=Mock(return_value=[self.detection]);self.cache.detect(self.key(),infer)
        with self.assertRaises(RuntimeError):self.cache.detect(self.key(content=b'new'),Mock(side_effect=RuntimeError('bad model')))
        self.cache.detect(self.key(),infer);self.assertEqual(infer.call_count,2)

    def test_independent_sessions(self):
        a=SnapshotCache();b=SnapshotCache();infer=Mock(return_value=[self.detection]);key=self.key()
        a.detect(key,infer);b.detect(key,infer);self.assertEqual(infer.call_count,2)

if __name__=='__main__':unittest.main()
