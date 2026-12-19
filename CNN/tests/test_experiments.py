import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from experiment_plan import inference_config, choose_candidate, branch_state
from finalize_tuning import can_reuse_evaluation
from optimize import process_alive
import experiment_log
from test_calibration import workspace_test_directory


def metric(score, signature='fixed-val'):
 return {'map_50_95':score,'map_50':score+.1,'dataset_signature':signature,'images':1300,'split':'val','partial_evaluation':False}


class ExperimentTests(unittest.TestCase):
 def test_inference_ablation_cannot_change_training(self):
  original={'learning_rate':1e-5,'min_size':384}
  result=inference_config(original,{'box_nms_thresh':.35})
  self.assertEqual(result['box_nms_thresh'],.35)
  self.assertNotIn('box_nms_thresh',original)
  with self.assertRaises(ValueError):inference_config(original,{'learning_rate':1e-3})
 def test_selection_ignores_test_and_requires_material_delta(self):
  candidates={'control':{'validation':metric(.4),'test':metric(.2)},'trial':{'validation':metric(.401),'test':metric(.9)}}
  self.assertEqual(choose_candidate(candidates,'control',.002),'control')
  candidates['trial']['validation']=metric(.41)
  candidates['trial']['test']=metric(.1)
  self.assertEqual(choose_candidate(candidates,'control',.002),'trial')
  candidates['trial']['validation']=metric(.5,'different')
  with self.assertRaises(ValueError):choose_candidate(candidates,'control')
 def test_partial_or_test_cannot_drive_selection(self):
  for key,value in (('split','test'),('partial_evaluation',True)):
   item=metric(.5);item[key]=value
   with self.assertRaises(ValueError):choose_candidate({'c':{'validation':metric(.4)},'x':{'validation':item}},'c')
 def source(self):
  return {'epoch':6,'config':{'epochs':6,'learning_rate':1e-5,'min_size':384,'seed':42},
          'model_state_dict':{'weight':torch.tensor([1.,2.])},'dataset_signatures':{'val':'fixed-val'},
          'optimizer_state_dict':{'state':{'moment':torch.tensor([.1])},'param_groups':[{'lr':2.5e-6}]},
          'scheduler_state_dict':{'last_epoch':6},'torch_rng_state':torch.get_rng_state(),'random_state':('state',),
          'best_val_map_50_95':.36,'bad_epochs':0,'history':[{'epoch':6}]}
 def test_branch_preserves_optimizer_weights_and_rng(self):
  source=self.source();config=inference_config(source['config'],{'box_nms_thresh':.35})
  result=branch_state(source,config,metric(.38),6,{'checkpoint':'source.pt'})
  self.assertEqual(result['config']['epochs'],12)
  self.assertEqual(source['config']['epochs'],6)
  self.assertIs(result['optimizer_state_dict'],source['optimizer_state_dict'])
  self.assertIs(result['model_state_dict'],source['model_state_dict'])
  self.assertIs(result['torch_rng_state'],source['torch_rng_state'])
  self.assertEqual(result['best_val_map_50_95'],.38)
  self.assertEqual(source['best_val_map_50_95'],.36)
  self.assertTrue(result['forked_from']['optimizer_and_rng_preserved'])
 def test_branch_rejects_changed_training_or_missing_state(self):
  source=self.source();config=dict(source['config'],seed=123)
  with self.assertRaises(ValueError):branch_state(source,config,metric(.4),6,{})
  wrong=metric(.4);wrong['split']='test'
  with self.assertRaises(ValueError):branch_state(source,source['config'],wrong,6,{})
  del source['optimizer_state_dict']
  with self.assertRaises(ValueError):branch_state(source,source['config'],metric(.4),6,{})
 def test_cached_evaluation_rejects_stale_hash_or_incomplete_rows(self):
  with workspace_test_directory() as tmp:
   folder=Path(tmp)
   m={'checkpoint_sha256':'weights','dataset_signature':'data','split':'val','partial_evaluation':False,
      'checkpoint_smoke_test':False,'source_images':2,'images':2}
   payload={'predictions':[{'image_id':0},{'image_id':1}],'checkpoint_sha256':'weights','dataset_signature':'data'}
   (folder/'val_metrics.json').write_text(json.dumps(m));(folder/'val_predictions.json').write_text(json.dumps(payload))
   self.assertTrue(can_reuse_evaluation(folder,'val','weights','data'))
   self.assertFalse(can_reuse_evaluation(folder,'val','new-weights','data'))
   payload['predictions'][1]['image_id']=0
   (folder/'val_predictions.json').write_text(json.dumps(payload))
   self.assertFalse(can_reuse_evaluation(folder,'val','weights','data'))
 def test_journal_append_and_immutable_snapshot(self):
  with workspace_test_directory() as tmp:
   root=Path(tmp);reports=root/'reports';source=root/'src';source.mkdir()
   (source/'model.py').write_text('version one');(root/'requirements.txt').write_text('torch')
   with patch.multiple(experiment_log,ROOT=root,REPORTS=reports,EVENTS=reports/'events.jsonl',JOURNAL=reports/'journal.md'):
    experiment_log.emit('X','planned',title='Toy experiment',reason='Measured comparison',config={'a':1})
    experiment_log.emit('X','measured',validation={'map_50_95':.42},note='Actual result')
    self.assertEqual(len(experiment_log.load_events()),2)
    self.assertIn('42.00%',(reports/'journal.md').read_text())
    experiment_log.snapshot('X',{'a':1})
    (source/'model.py').write_text('version two')
    experiment_log.snapshot('X',{'a':2})
    self.assertEqual((reports/'snapshots/X/src/model.py').read_text(),'version one')
    self.assertEqual(json.loads((reports/'snapshots/X/config.json').read_text()),{'a':1})
    with self.assertRaises(ValueError):experiment_log.verify_snapshot('X')
    experiment_log.render();self.assertEqual(len(experiment_log.load_events()),2)
 def test_process_check_is_non_destructive(self):
  self.assertTrue(process_alive(os.getpid()))
 def test_nms_override_keeps_all_weights_compatible(self):
  from detector import build_detector
  base=build_detector({'min_size':384,'max_size':640})
  candidate=build_detector({'min_size':384,'max_size':640,'box_nms_thresh':.35})
  candidate.load_state_dict(base.state_dict(),strict=True)
  self.assertEqual(base.roi_heads.nms_thresh,.5)
  self.assertEqual(candidate.roi_heads.nms_thresh,.35)


if __name__=='__main__':unittest.main()
