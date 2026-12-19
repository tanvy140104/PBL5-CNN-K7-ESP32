import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'improvement'))
from continuation import continuation_criteria
class ContinuationPolicyTests(unittest.TestCase):
    def setUp(self):
        self.reference={'split':'val','images':1300,'partial_evaluation':False,'eligible':True,'qualification_checks':{'map':True},'map_50_95':.4448,'dataset_signature':'same-dataset',
          'operating_point_calibrated':{'per_class':{'fire':{'precision':.89,'recall':.83,'f1':.86},'smoke':{'precision':.87,'recall':.65,'f1':.746}}}}
    def test_requires_improvement_over_current_reference(self):
        criteria=continuation_criteria(self.reference,'current-model-sha')
        self.assertGreater(criteria['map_min'],self.reference['map_50_95'])
        self.assertGreater(criteria['f1_min']['smoke'],self.reference['operating_point_calibrated']['per_class']['smoke']['f1'])
        self.assertGreater(criteria['precision_min']['smoke'],.85)
        self.assertEqual(criteria['reference_checkpoint_sha256'],'current-model-sha')
    def test_rejects_test_and_partial_validation(self):
        for updates in ({'split':'test'},{'images':100},{'partial_evaluation':True}):
            with self.subTest(updates=updates),self.assertRaises(ValueError):continuation_criteria({**self.reference,**updates},'sha')
    def test_rejects_unqualified_reference(self):
        for updates in ({'eligible':False},{'qualification_checks':{}},{'qualification_checks':{'map':False}}):
            with self.subTest(updates=updates),self.assertRaises(ValueError):continuation_criteria({**self.reference,**updates},'sha')
    def test_rejects_nonfinite_metric(self):
        self.reference['map_50_95']=float('nan')
        with self.assertRaises(ValueError):continuation_criteria(self.reference,'sha')
if __name__=='__main__':unittest.main()
