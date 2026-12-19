"""Prevent silent use of baseline weights and preserve prediction provenance."""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
sys.path.insert(0,str(ROOT/'tests'))
from test_calibration import workspace_test_directory
import predict


class PredictionSelectionTests(unittest.TestCase):
    def fixture(self,directory):
        root = Path(directory)
        checkpoint = root/'outputs/selected/best.pt'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b'unit-test weights, not a real model')
        registry = root/'reports/BEST_MODEL.json'
        registry.parent.mkdir()
        data = {'checkpoint':'outputs/selected/best.pt','checkpoint_sha256':predict.checkpoint_sha256(checkpoint),
                'selection_split':'val','test_pending':False,'run_id':'SELECTED'}
        registry.write_text(json.dumps(data))
        return root,checkpoint,registry,data

    def test_default_selects_registry_not_old_baseline(self):
        with workspace_test_directory() as directory:
            root,checkpoint,_,_ = self.fixture(directory)
            baseline = root/'outputs/homefire_k7/best.pt'
            baseline.parent.mkdir()
            baseline.write_bytes(b'old weights')
            with patch.object(predict,'ROOT',root):
                selected,meta = predict.resolve_checkpoint()
            self.assertEqual(selected,checkpoint.resolve())
            self.assertEqual(meta['run_id'],'SELECTED')

    def test_pending_or_test_selected_registry_cannot_be_default(self):
        with workspace_test_directory() as directory:
            root,_,registry,data = self.fixture(directory)
            for change in ({'test_pending':True},{'selection_split':'test'}):
                registry.write_text(json.dumps({**data,**change}))
                with patch.object(predict,'ROOT',root),self.assertRaises(ValueError):
                    predict.resolve_checkpoint()

    def test_changed_weight_bytes_are_rejected(self):
        with workspace_test_directory() as directory:
            root,checkpoint,_,_ = self.fixture(directory)
            checkpoint.write_bytes(b'different weights')
            with patch.object(predict,'ROOT',root),self.assertRaises(ValueError):
                predict.resolve_checkpoint()

    def test_explicit_checkpoint_remains_available_with_bad_registry(self):
        with workspace_test_directory() as directory:
            root,checkpoint,registry,_ = self.fixture(directory)
            registry.write_text('invalid json')
            with patch.object(predict,'ROOT',root):
                selected,meta = predict.resolve_checkpoint(checkpoint)
            self.assertEqual(selected,checkpoint.resolve())
            self.assertEqual(meta['selection_source'],'explicit_checkpoint')

    def test_missing_registry_does_not_silently_fall_back(self):
        with workspace_test_directory() as directory:
            root = Path(directory)
            with patch.object(predict,'ROOT',root),self.assertRaises(FileNotFoundError):
                predict.resolve_checkpoint()

    def test_prediction_json_identifies_the_weights_actually_loaded(self):
        class Detector:
            def eval(self):
                return self
            def __call__(self,images):
                return [{'boxes':torch.tensor([[2.,3.,12.,15.]]),
                         'scores':torch.tensor([.8]),'labels':torch.tensor([1])}]
        with workspace_test_directory() as directory:
            root,checkpoint,_,data = self.fixture(directory)
            image = root/'sample.png'
            output = root/'result.png'
            Image.new('RGB',(32,24),'white').save(image)
            args = ['predict.py','--image',str(image),'--output',str(output),'--device','cpu']
            with patch.object(predict,'ROOT',root),patch.object(sys,'argv',args), \
                 patch.object(predict,'load_detector',return_value=(Detector(),{'epoch':4,'config':{'smoke_test':False}})) as load:
                predict.main()
            load.assert_called_once_with(checkpoint.resolve(),torch.device('cpu'))
            actual = json.loads(output.with_suffix('.json').read_text())
            self.assertEqual(actual['checkpoint'],str(checkpoint.resolve()))
            self.assertEqual(actual['checkpoint_sha256'],data['checkpoint_sha256'])
            self.assertEqual(actual['checkpoint_epoch'],4)
            self.assertEqual(actual['model_selection']['run_id'],'SELECTED')
            self.assertEqual(actual['score_thresholds'],{'fire':.5,'smoke':.5})
            self.assertEqual(actual['detections'][0]['class_id_yolo'],0)
            self.assertEqual(actual['detections'][0]['name'],'fire')
            self.assertTrue(output.is_file())


if __name__=='__main__':
    unittest.main()
