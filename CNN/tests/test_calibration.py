import json
import sys
import shutil
import uuid
from contextlib import contextmanager
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from calibration import checkpoint_sha256,load_thresholds
import finalize_tuning

WORKSPACE = Path(__file__).resolve().parents[1]
TEST_TEMP = WORKSPACE / "tests" / "_tmp"
TEST_TEMP.mkdir(exist_ok=True)
if not TEST_TEMP.resolve().is_relative_to(WORKSPACE):
 raise RuntimeError("Temporary test files must stay inside workspace")


@contextmanager
def workspace_test_directory():
 path = TEST_TEMP / ('case-' + uuid.uuid4().hex)
 path.mkdir()
 if not path.resolve().is_relative_to(WORKSPACE):
  raise RuntimeError('Test directory outside workspace')
 try:
  yield str(path)
 finally:
  # Verify the resolved target again before recursive cleanup on Windows.
  if not path.resolve().is_relative_to(TEST_TEMP.resolve()) or path.resolve() == TEST_TEMP.resolve():
   raise RuntimeError('Unsafe test cleanup target')
  shutil.rmtree(path)


class CalibrationAndSelectionTests(unittest.TestCase):
 def test_calibration_bound_to_validation_and_checkpoint(self):
  with workspace_test_directory() as tmp:
   root=Path(tmp);weights=root/'weights.pt';weights.write_bytes(b'first weights')
   calibration=root/'calibration.json'
   value={'source_split':'val','partial_evaluation':False,'checkpoint_sha256':checkpoint_sha256(weights),
          'yolo_classes':{'0':'fire','1':'smoke'},'thresholds':{'fire':.7,'smoke':.2}}
   calibration.write_text(json.dumps(value))
   self.assertEqual(load_thresholds(calibration,weights),{1:.7,2:.2})
   weights.write_bytes(b'new weights')
   with self.assertRaises(ValueError):load_thresholds(calibration,weights)
   value['source_split']='test';calibration.write_text(json.dumps(value))
   with self.assertRaises(ValueError):load_thresholds(calibration,weights)
 def test_checkpoint_selection_uses_validation_not_test(self):
  def metric(value,path):
   return {'map_50':value,'map_50_95':value,'image_presence_accuracy':.5,'dataset_signature':'same-data',
           'checkpoint':path,'operating_point':{'macro_precision':.5,'macro_recall':.4,'macro_f1':.45,
           'per_class':{'fire':{'recall':.4},'smoke':{'recall':.4}}},
           'per_class':{'fire':{'map_50':value,'map_50_95':value},'smoke':{'map_50':value,'map_50_95':value}}}
  with workspace_test_directory() as tmp:
   root=Path(tmp);baseline=root/'outputs/homefire_k7';candidate=root/'outputs/tuned'
   baseline.mkdir(parents=True);candidate.mkdir(parents=True)
   for folder,val,test,path in ((baseline,.3,.2,'baseline.pt'),(candidate,.2,.9,'candidate.pt')):
    for split,score in (('val',val),('test',test)):
     (folder/f'{split}_metrics_full.json').write_text(json.dumps(metric(score,path)))
   previous=finalize_tuning.ROOT;finalize_tuning.ROOT=root
   try:
    result=finalize_tuning.compare(candidate)
    self.assertFalse(result['candidate_improved_validation'])
    self.assertEqual(result['recommended_checkpoint'],'baseline.pt')
    (candidate/'val_metrics_full.json').write_text(json.dumps(metric(.4,'candidate.pt')))
    (candidate/'test_metrics_full.json').write_text(json.dumps(metric(.1,'candidate.pt')))
    result=finalize_tuning.compare(candidate)
    self.assertTrue(result['candidate_improved_validation'])
    self.assertEqual(result['recommended_checkpoint'],'candidate.pt')
   finally:finalize_tuning.ROOT=previous


if __name__=='__main__':unittest.main()
