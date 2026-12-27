import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace
import numpy as np
import webcam_open

class TestWebcam(unittest.TestCase):
    def test_focus_profile(self):
        args=SimpleNamespace(profile="desk",objects=None,confidence=None)
        objects,confidence=webcam_open.get_settings(args)
        self.assertEqual(objects,["mobile phone","book","coffee cup","eyeglasses"])
        self.assertEqual(confidence,.25)
    def test_camera_released_when_quit(self):
        frame=np.zeros((240,320,3),dtype=np.uint8)
        cap=Mock()
        cap.isOpened.return_value=True
        cap.read.return_value=(True,frame)
        model=Mock()
        args=SimpleNamespace(profile=None,objects="book",confidence=.25,camera=0,image=None)
        with patch.object(webcam_open,"parse_args",return_value=args), \
             patch.object(webcam_open,"YOLOE",return_value=model), \
             patch.object(webcam_open,"detect",return_value=(frame,None)), \
             patch.object(webcam_open.cv2,"VideoCapture",return_value=cap), \
             patch.object(webcam_open.cv2,"imshow"), \
             patch.object(webcam_open.cv2,"waitKey",return_value=ord("q")), \
             patch.object(webcam_open.cv2,"destroyAllWindows") as close:
            webcam_open.main()
        cap.release.assert_called_once()
        close.assert_called_once()

if __name__=="__main__":
    unittest.main()
