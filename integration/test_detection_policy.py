import unittest
from detection_policy import select_detections

class DetectionPolicyTests(unittest.TestCase):
    def test_smoke_threshold_drops_weak_smoke_and_keeps_fire_operating_point(self):
        boxes=[[0,0,10,10]]*4
        records=select_detections(boxes,[.6,.79,.8,.9],[1,2,2,2],{1:.5,2:.8})
        self.assertEqual([r['name'] for r in records],['fire','smoke','smoke'])
        self.assertEqual([r['score'] for r in records],[.6,.8,.9])

    def test_nan_scores_and_invalid_boxes_do_not_create_alerts(self):
        records=select_detections([[0,0,10,10],[2,0,1,10],[0,0,float('nan'),10]],[float('nan'),.99,.99],[2,2,2],{1:.5,2:.8})
        self.assertEqual(records,[])

if __name__=='__main__':unittest.main()
