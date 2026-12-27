import unittest
import numpy as np
from vision_runtime import Detection,BoxSmoother,settings,annotate,object_counts
class VisionRuntimeTests(unittest.TestCase):
    def test_profiles(self):
        self.assertEqual(settings('coco').weight,'yolo11n.pt')
        self.assertEqual(settings('everyday').weight,'yolo26s-objv1-150.pt')
        self.assertEqual(settings('everyday').confidence,.35)
        self.assertEqual(len(settings('broad').names),19)
        self.assertEqual(len(settings('desk').names),4)
        self.assertEqual(settings('desk-precise').confidence,.45)
    def test_custom(self):
        self.assertEqual(settings('broad',' phone, cup, phone ').names,('phone','cup'))
        with self.assertRaises(ValueError):settings('coco','cup')
    def test_smoothing_never_creates_detection(self):
        s=BoxSmoother();a=Detection('book',.8,(1,1,100,100))
        s.update([a]);self.assertEqual(s.update([]),[])
    def test_smoothing_one_to_one(self):
        s=BoxSmoother();a=Detection('book',.8,(1,1,100,100))
        s.update([a])
        b=Detection('book',.7,(5,5,104,104));c=Detection('book',.6,(200,200,300,300))
        r=s.update([b,c])
        self.assertEqual(len(r),2);self.assertEqual(r[0].confidence,.7)
        self.assertLess(r[0].box[0],5);self.assertEqual(r[1],c)
    def test_smoothing_no_cross_label(self):
        s=BoxSmoother();s.update([Detection('book',.8,(1,1,100,100))])
        d=Detection('phone',.7,(5,5,104,104));self.assertEqual(s.update([d]),[d])
    def test_render_and_count(self):
        frame=np.zeros((240,360,3),np.uint8);d=Detection('book',.8,(40,50,150,180))
        out=annotate(frame,[d],dashboard=True)
        self.assertEqual(out.shape,frame.shape);self.assertTrue(out.any())
        self.assertFalse(frame.any());self.assertEqual(object_counts([d,d]),{'book':2})
if __name__=='__main__':unittest.main()
