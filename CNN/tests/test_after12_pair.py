"""Search safeguards: control confounds, resumed epoch accounting and stopping."""
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))
from test_calibration import workspace_test_directory
import torch

spec = importlib.util.spec_from_file_location('after12_pair', ROOT/'reports/helpers/run_after12_pair.py')
pair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pair)


class PairTests(unittest.TestCase):
    def test_counts_both_arms_and_recovered_epochs(self):
        with workspace_test_directory() as temporary:
            directory = Path(temporary)
            with patch.object(pair, 'ROOT', directory):
                self.check_epoch_accounting(directory)

    def check_epoch_accounting(self, directory):
            folder = directory/'outputs/experiments/pair'
            ledger = {'rounds': [{'round_id': 'pair', 'arm_ids': ['c', 't']}]}
            for run, epochs in (('c', 3), ('t', 2)):
                target = folder/run
                target.mkdir(parents=True)
                torch.save({'epoch': epochs, 'history': [{'epoch': i} for i in range(1, epochs+1)]}, target/'last.pt')
            self.assertEqual(pair.used_epochs(ledger), 5)
            torch.save({'epoch': 3, 'history': [{'epoch': 1}, {'epoch': 3}]}, folder/'t/last.pt')
            with self.assertRaises(ValueError):
                pair.used_epochs(ledger)

    def test_inherited_history_is_not_a_new_training_arm(self):
        with workspace_test_directory() as temporary:
            directory = Path(temporary)
            with patch.object(pair, 'ROOT', directory):
                target = directory/'outputs/experiments/p/c'
                target.mkdir(parents=True)
                torch.save({'forked_from': {'epoch': 12}, 'epoch': 13, 'history': []}, target/'last.pt')
                with self.assertRaises(ValueError):
                    pair.used_epochs({'rounds': [{'round_id': 'p', 'arm_ids': ['c']}]})

    def test_rejects_pair_with_lr_confounded_treatment(self):
        config = json.loads((ROOT/'configs/homefire_k7.json').read_text(encoding='utf-8-sig'))
        common = {'epochs': 4, 'evaluate_initialization': True, 'box_reg_loss_weight': 1.0}
        arms = [{'id': 'c', 'overrides': common},
                {'id': 't', 'overrides': {**common, 'box_reg_loss_weight': 2.0}}]
        configs, changed = pair.validate_pair(config, arms)
        self.assertEqual(changed, 'box_reg_loss_weight')
        arms[1]['overrides']['learning_rate'] = config['learning_rate']/2
        with self.assertRaises(ValueError):
            pair.validate_pair(config, arms)

    def test_only_completed_pairs_count_toward_plateau(self):
        ledger = {'rounds': [{'completed': True, 'material_gain': False},
                              {'completed': True, 'material_gain': True},
                              {'completed': True, 'material_gain': False},
                              {'completed': False}]}
        self.assertEqual(pair.plateau_count(ledger), 1)
        ledger['rounds'][-1] = {'completed': True, 'material_gain': False}
        self.assertEqual(pair.plateau_count(ledger), 2)


if __name__ == '__main__':
    unittest.main()
