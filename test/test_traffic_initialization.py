import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training'))
from traffic_initialization import inherit_base
from transfer_models import make_model


class TrafficInitializationTests(unittest.TestCase):
    def test_pretrained_action_and_value_are_preserved_in_both_arms(self):
        torch.set_num_threads(1); torch.manual_seed(33)
        old=make_model('acppo',60); raw=torch.randn(2,4,94); actions=torch.randint(5,(2,4))
        expected=old.evaluate_actions(raw[...,:60],actions)
        with TemporaryDirectory() as t:
            path=Path(t)/'parent.pt'; torch.save(dict(algo='acppo',obs_dim=60,steps=123,seed=33,model=old.state_dict()),path)
            for bits in ('000','111'):
                torch.manual_seed(17); child=make_model('acppo',94,modules=bits)
                lineage=inherit_base(child,path); self.assertEqual(lineage['parent_training_steps'],123)
                for a,b in zip(expected,child.evaluate_actions(raw,actions)):
                    torch.testing.assert_close(a,b,rtol=0,atol=1e-6)
            torch.save(dict(algo='seac',obs_dim=60,steps=123,model={}),path)
            with self.assertRaises(ValueError): inherit_base(child,path)


if __name__=='__main__':unittest.main()
