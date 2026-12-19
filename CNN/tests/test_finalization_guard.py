"""Premature final reporting must never mutate selection or launch test inference."""
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('final_after12', ROOT/'reports/helpers/finalize_after12.py')
final = importlib.util.module_from_spec(spec)
spec.loader.exec_module(final)


class FinalizationGuardTests(unittest.TestCase):
    def test_unfinished_round_cannot_lock_or_start_test(self):
        ledger = {'rounds':[{'completed':False}]}
        for flags in ([],['--close-search']):
            with patch.object(final,'read_json',return_value=ledger), \
                 patch.object(final.pair,'used_epochs',return_value=3), \
                 patch.object(final,'save_json') as save, \
                 patch.object(final,'FinalRunner') as runner, \
                 patch.object(final.subprocess,'run') as child, \
                 patch.object(sys,'argv',['finalize_after12.py',*flags]):
                with self.assertRaises(ValueError):
                    final.main()
                save.assert_not_called()
                runner.assert_not_called()
                child.assert_not_called()

    def test_one_plateau_round_is_not_completion(self):
        ledger = {'rounds':[{'completed':True,'material_gain':False}]}
        with self.assertRaises(ValueError):
            final.stop_reason(ledger,8)

    def test_material_gain_resets_streak(self):
        ledger = {'rounds':[{'completed':True,'material_gain':False},
                            {'completed':True,'material_gain':True},
                            {'completed':True,'material_gain':False}]}
        with self.assertRaises(ValueError):
            final.stop_reason(ledger,20)
        ledger['rounds'].append({'completed':True,'material_gain':False})
        self.assertIn('Two consecutive',final.stop_reason(ledger,24))

    def test_budget_can_stop_search_but_cannot_hide_overrun(self):
        ledger = {'rounds':[{'completed':True,'material_gain':True}]}
        self.assertIn('budget',final.stop_reason(ledger,24))
        with self.assertRaises(ValueError):
            final.stop_reason(ledger,25)


if __name__=='__main__':
    unittest.main()
