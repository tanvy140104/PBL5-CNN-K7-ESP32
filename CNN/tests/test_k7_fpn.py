import sys,unittest
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'improvement'))
from detector import K7Backbone,build_detector
from k7_fpn import K7ContextFPN,build_model,initialize_from_k7

class K7FPNTests(unittest.TestCase):
    def test_preserves_original_coarse_feature_and_emits_three_scales(self):
        original=K7Backbone().eval();new=K7ContextFPN().eval()
        result=new.load_state_dict(original.state_dict(),strict=False)
        self.assertFalse(result.unexpected_keys)
        x=torch.randn(1,3,64,80)
        with torch.no_grad():expected=original(x);actual=new(x)
        self.assertEqual(list(actual),['0','1','pool'])
        self.assertEqual(actual['0'].shape[-2:],(16,20))
        self.assertTrue(torch.allclose(actual['1'],expected,atol=1e-6))
        self.assertEqual(new.block1[0].kernel_size,(7,7))
    def test_migrates_all_existing_detector_parameters_without_partial_rpn(self):
        config={'min_size':64,'max_size':80}
        original=build_detector(config);new=build_model(config)
        result=initialize_from_k7(new,{'config':{'architecture':'CNN_K7_FasterRCNN_v1'},'model_state_dict':original.state_dict()})
        self.assertGreater(result['new_tensors'],0)
        for key,value in original.state_dict().items():self.assertTrue(torch.equal(value,new.state_dict()[key]),key)

if __name__=='__main__':unittest.main()
