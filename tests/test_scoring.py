import unittest
from benchmark import score

class TestScoring(unittest.TestCase):
    def test_match(self):
        box=[.1,.1,.5,.5]
        self.assertEqual(score([box],[(.9,box)],{1}),(1,0,0,0))
    def test_verified_negative(self):
        self.assertEqual(score([],[(.9,[.1,.1,.5,.5])],{0}),(0,1,0,0))
    def test_unreviewed(self):
        self.assertEqual(score([],[(.9,[.1,.1,.5,.5])],set()),(0,0,0,1))
    def test_duplicate(self):
        box=[.1,.1,.5,.5]
        self.assertEqual(score([box],[(.9,box),(.8,box)],{1}),(1,1,0,0))
    def test_missed(self):
        self.assertEqual(score([[.1,.1,.5,.5]],[],{1}),(0,0,1,0))
    def test_reviewed_positive_without_box(self):
        self.assertEqual(score([],[(.9,[.1,.1,.5,.5])],{1}),(0,0,0,1))

if __name__=="__main__":
    unittest.main()
