import hashlib,json,tempfile,unittest
from pathlib import Path
from model_selection import resolve_active_model,BASELINE_SHA,ARCHITECTURE

class ModelSelectionTests(unittest.TestCase):
    def fixture(self,root):
        run=root/'CNN/outputs/improvement/run';run.mkdir(parents=True)
        (root/'integration').mkdir();(root/'CNN/improvement').mkdir()
        code=root/'CNN/improvement/k7_fpn.py';code.write_text('fixture architecture')
        checkpoint=run/'best.pt';checkpoint.write_bytes(b'fixture model')
        digest=hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        cal={'source_split':'val','partial_evaluation':False,'checkpoint_sha256':digest,'yolo_classes':{'0':'fire','1':'smoke'},'dataset_signature':'fixture'}
        decision={'eligible_for_deployment':True,'architecture':ARCHITECTURE,'pretrained':False,'test_used_for_selection':False,
          'selection_split':'val','selected_epoch':1,'checkpoint_sha256':digest,'baseline_checkpoint_sha256':BASELINE_SHA,
          'validation':{'images':1300,'partial_evaluation':False,'qualification_checks':{'map':True,'smoke_f1':True},'dataset_signature':'fixture'},
          'test':{'images':1300,'partial_evaluation':False,'split':'test'}}
        (run/'calibration.json').write_text(json.dumps(cal));(run/'decision.json').write_text(json.dumps(decision))
        info={'schema_version':1,'kind':'custom_k7_context_fpn','selection_split':'val','pretrained':False,'test_evaluation_complete':True,
          'checkpoint':checkpoint.relative_to(root).as_posix(),'calibration':(run/'calibration.json').relative_to(root).as_posix(),
          'decision':(run/'decision.json').relative_to(root).as_posix(),'checkpoint_sha256':digest,'model_code_sha256':hashlib.sha256(code.read_bytes()).hexdigest()}
        (root/'integration/active_model.json').write_text(json.dumps(info));return run,decision
    def test_missing_registry_preserves_baseline(self):
        with tempfile.TemporaryDirectory() as tmp:self.assertIsNone(resolve_active_model(tmp))
    def test_only_qualified_matching_artifacts_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,decision=self.fixture(root)
            self.assertEqual(resolve_active_model(root)['checkpoint'],run/'best.pt')
            decision['eligible_for_deployment']=False;(run/'decision.json').write_text(json.dumps(decision))
            with self.assertRaises(ValueError):resolve_active_model(root)
    def test_changed_weights_or_architecture_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,_=self.fixture(root);(run/'best.pt').write_bytes(b'changed')
            with self.assertRaises(ValueError):resolve_active_model(root)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);run,_=self.fixture(root);(root/'CNN/improvement/k7_fpn.py').write_text('changed')
            with self.assertRaises(ValueError):resolve_active_model(root)

if __name__=='__main__':unittest.main()
