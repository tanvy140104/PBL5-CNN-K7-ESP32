import copy,json,tempfile,unittest
from pathlib import Path
import torch
from torch import nn
from k7_inference import fuse_backbone_batchnorm,load_runtime_profile
ROOT=Path(__file__).resolve().parents[1]
class K7InferenceTests(unittest.TestCase):
    def test_fusion_preserves_all_four_block_outputs(self):
        model=nn.Module();model.backbone=nn.Module()
        for name in ('block1','block2','block3','block4'):setattr(model.backbone,name,nn.Sequential(nn.Conv2d(3,3,3,padding=1),nn.BatchNorm2d(3),nn.ReLU()))
        model.eval();old=copy.deepcopy(model);x=torch.randn(1,3,17,23)
        self.assertEqual(fuse_backbone_batchnorm(model),4)
        with torch.inference_mode():
            for name in ('block1','block2','block3','block4'):torch.testing.assert_close(getattr(model.backbone,name)(x),getattr(old.backbone,name)(x))
    def test_fusion_rejects_training_model(self):
        with self.assertRaises(ValueError):fuse_backbone_batchnorm(nn.Module())
    def test_missing_profile_keeps_standard_inference(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'integration/checks',prefix='profile_test_') as folder:
            self.assertTrue(Path(folder).resolve().is_relative_to(ROOT.resolve()));self.assertIsNone(load_runtime_profile(folder,'sha'))
    def test_profile_cannot_be_reused_for_other_checkpoint(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'integration/checks',prefix='profile_test_') as folder:
            base=Path(folder);self.assertTrue(base.resolve().is_relative_to(ROOT.resolve()));(base/'integration').mkdir()
            (base/'integration/inference_profile.json').write_text(json.dumps({'schema_version':1,'name':'K7_FUSED_SENSITIVITY_V1','checkpoint_sha256':'other','training_performed':False,'selection_split':'val','context_enabled':False,'context_trigger':.6}),encoding='utf-8')
            with self.assertRaises(ValueError):load_runtime_profile(base,'current')
if __name__=='__main__':unittest.main()
