import importlib.util
import json
import sys
import unittest
from pathlib import Path

import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import training_losses as loss_module
import train as active_train
import common as active_common


class DetectionLossTests(unittest.TestCase):
 def test_weight_scales_box_term_in_shared_gradient(self):
  x=torch.tensor(0.,requires_grad=True)
  losses={'loss_classifier':(x-1).square(),'loss_box_reg':(x-3).square()}
  weighted,raw=loss_module.detection_loss(losses,2.)
  self.assertEqual(float(raw.detach()),10.)
  self.assertEqual(float(weighted.detach()),19.)
  weighted.backward();self.assertEqual(float(x.grad),-14.)
  self.assertEqual(float(losses['loss_box_reg'].detach()),9.)
 def test_default_retains_original_gradient(self):
  x=torch.tensor(0.,requires_grad=True)
  weighted,raw=loss_module.detection_loss({'loss_classifier':(x-1).square(),'loss_box_reg':(x-3).square()})
  torch.testing.assert_close(weighted,raw)
  weighted.backward();self.assertEqual(float(x.grad),-8.)
 def test_invalid_coefficients_or_missing_roi_loss_rejected(self):
  for weight in (0.,-1.,float('nan'),float('inf'),True,10.):
   with self.assertRaises(ValueError):loss_module.detection_loss({'loss_box_reg':torch.tensor(.1)},weight)
  with self.assertRaises(ValueError):loss_module.detection_loss({'loss_classifier':torch.tensor(.1)},2.)
 def test_actual_optimizer_step_reports_raw_and_weighted_loss(self):
  class Toy(torch.nn.Module):
   def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.tensor(0.))
   def forward(self,images,targets):return {'loss_classifier':(self.weight-.1).square(),'loss_box_reg':(self.weight-.3).square()}
  model=Toy();optimizer=torch.optim.SGD(model.parameters(),lr=.1)
  loader=[((torch.zeros(1),),({'dummy':torch.tensor(0)},))]
  metrics=active_train.train_epoch(model,loader,optimizer,torch.device('cpu'),box_reg_loss_weight=2.)
  self.assertAlmostEqual(float(model.weight.detach()),.14,places=6)
  self.assertAlmostEqual(metrics['loss'],.19,places=6)
  self.assertAlmostEqual(metrics['raw_loss'],.10,places=6)
 def test_config_validation_is_backward_compatible(self):
  config=json.loads((ROOT/'configs/homefire_k7.json').read_text(encoding='utf-8-sig'))
  active_common.validate_config(config)
  active_common.validate_config(dict(config,box_reg_loss_weight=2.))
  with self.assertRaises(ValueError):active_common.validate_config(dict(config,box_reg_loss_weight=float('nan')))


if __name__=='__main__':unittest.main()
