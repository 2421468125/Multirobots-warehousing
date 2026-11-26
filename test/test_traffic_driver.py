"""Budget and reuse rules for the bounded traffic experiment; no training needed."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from run_traffic_ablation import GROUPS, clean_attempt, prior, schedule, write_json


class TrafficDriverTests(unittest.TestCase):
    def test_screen_budget_includes_frozen_scoring(self):
        stages=schedule(100_000,False)
        ceiling=sum(len(GROUPS)*m*k*max(1,len(c))*(80 if suite=='corridor' else 500)
                    for _,_,suite,m,k,c in stages)
        self.assertEqual(ceiling,185_120)
        self.assertLess(8*100_000+ceiling,1_000_000)
        self.assertIn(('primary-test',100_000,'test',12,2,['4:4']),stages)
        self.assertEqual(GROUPS[0],'000')

    def test_exact_receipts_and_new_attempt(self):
        with TemporaryDirectory() as d:
            base=Path(d)/'111'; self.assertEqual(clean_attempt(base),base); base.mkdir()
            (base/'metrics.jsonl').write_text('old',encoding='utf8')
            path=clean_attempt(base); self.assertNotEqual(path,base); path.mkdir()
            rec={'modules':'111','seed':7,'signature':'A'}; write_json(path/'completed.json',rec)
            self.assertEqual(list(prior(base,rec)),[path]); self.assertFalse(list(prior(base,{**rec,'signature':'B'})))
            self.assertEqual((base/'metrics.jsonl').read_text(),'old')


if __name__=='__main__': unittest.main()
