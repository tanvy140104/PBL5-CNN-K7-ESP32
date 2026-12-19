import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from data import yolo_to_target
from metrics import DetectionMAP
from train import train_epoch,make_loader
from reporting import confidence_curves


def pred(boxes,labels,scores):
 return {'boxes':torch.tensor(boxes,dtype=torch.float32).reshape(-1,4),'labels':torch.tensor(labels,dtype=torch.int64),'scores':torch.tensor(scores)}


class DetailedMetricsTests(unittest.TestCase):
 def test_presence_accuracy_ignores_localization_but_ap_does_not(self):
  target=yolo_to_target([(0,.2,.2,.2,.2)],100,100,0)
  metric=DetectionMAP()
  metric.update([pred([[70,70,90,90]],[1],[.9])],[target])
  result=metric.compute()
  self.assertEqual(result['image_presence_accuracy'],1.)
  self.assertEqual(result['map_50'],0.)
  self.assertEqual(result['operating_point']['per_class']['fire']['fp'],1)
  self.assertEqual(result['operating_point']['per_class']['fire']['fn'],1)
 def test_wrong_class_confusion(self):
  target=yolo_to_target([(0,.5,.5,.4,.4)],100,100,0)
  metric=DetectionMAP();metric.update([pred([[30,30,70,70]],[2],[.9])],[target])
  result=metric.compute()
  self.assertEqual(result['image_presence_accuracy'],0.)
  self.assertEqual(result['detection_confusion']['matrix'][0][1],1)
  self.assertEqual(result['image_presence_confusion']['matrix'][1][2],1)
 def test_negative_image_accuracy(self):
  metric=DetectionMAP();metric.update([pred([],[],[])],[yolo_to_target([],100,100,0)])
  result=metric.compute()
  self.assertEqual(result['image_presence_accuracy'],1.)
  self.assertEqual(result['image_presence_confusion']['matrix'][0][0],1)
  self.assertEqual(result['detection_confusion']['matrix'],[[0,0,0],[0,0,0],[0,0,0]])
 def test_threshold_changes_operating_point_not_ap(self):
  target=yolo_to_target([(1,.5,.5,.4,.4)],100,100,0)
  prediction=pred([[30,30,70,70]],[2],[.2])
  high=DetectionMAP();low=DetectionMAP({1:.5,2:.1})
  for metric in (high,low):metric.update([prediction],[target])
  self.assertEqual(high.compute()['map_50'],low.compute()['map_50'])
  self.assertEqual(high.compute()['operating_point']['per_class']['smoke']['recall'],0.)
  self.assertEqual(low.compute()['operating_point']['per_class']['smoke']['recall'],1.)
  curves=confidence_curves(high.records,high.ground_truths)
  self.assertGreater(curves['smoke']['best_f1_point_on_this_split']['f1'],0.)
 def test_accumulation_handles_last_partial_window(self):
  class Toy(torch.nn.Module):
   def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.tensor(0.))
   def forward(self,images,targets):return {'loss_reg':(self.weight-images[0]).square().sum()}
  model=Toy();optimizer=torch.optim.SGD(model.parameters(),lr=.1)
  loader=[((torch.tensor([v]),),({'dummy':torch.tensor(0)},)) for v in (.1,.3,.5)]
  train_epoch(model,loader,optimizer,torch.device('cpu'),accumulation_steps=2)
  self.assertAlmostEqual(float(model.weight.detach()),.132,places=6)
 def test_sampler_only_weights_smoke_presence(self):
  class Samples(torch.utils.data.Dataset):
   annotations=[[(0,.5,.5,.2,.2)],[(1,.5,.5,.2,.2)],[]]
   def __len__(self):return 3
   def __getitem__(self,i):return torch.zeros(3,8,8),{}
  loader=make_loader(Samples(),{'batch_size':1,'workers':0,'smoke_sampling_multiplier':2},True,torch.Generator().manual_seed(42))
  self.assertEqual(loader.sampler.weights.tolist(),[1.,2.,1.])


 def test_batchnorm_statistics_can_be_frozen(self):
  class ToyBN(torch.nn.Module):
   def __init__(self):super().__init__();self.bn=torch.nn.BatchNorm2d(1)
   def forward(self,images,targets):return {'loss':self.bn(images[0].unsqueeze(0)).square().mean()}
  model=ToyBN();before=model.bn.running_mean.clone()
  optimizer=torch.optim.SGD(model.parameters(),lr=.01)
  loader=[((torch.ones(1,2,2)*.1,),({'dummy':torch.tensor(0)},))]
  train_epoch(model,loader,optimizer,torch.device('cpu'),freeze_bn_stats=True)
  self.assertEqual(int(model.bn.num_batches_tracked),0)
  torch.testing.assert_close(model.bn.running_mean,before)
  self.assertFalse(model.bn.training)
 def test_proposal_configuration_keeps_checkpoint_compatible(self):
  from detector import build_detector
  base=build_detector({'min_size':384,'max_size':640})
  candidate=build_detector({'min_size':384,'max_size':640,'rpn_pre_nms_top_n_test':2000,'rpn_post_nms_top_n_test':1000})
  self.assertEqual(base.rpn._post_nms_top_n['testing'],150)
  self.assertEqual(candidate.rpn._post_nms_top_n['testing'],1000)
  candidate.load_state_dict(base.state_dict(),strict=True)


if __name__=='__main__':unittest.main()
