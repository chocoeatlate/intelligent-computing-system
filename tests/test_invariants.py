import unittest
import tempfile,shutil
from pathlib import Path
from unittest.mock import patch
from src.common import ROOT
from src.training import save_float
import torch
from src.model import SmallCNN,macs
from src.training import structured,unstructured
class Invariants(unittest.TestCase):
    def test_shape_and_count(self):
        m=SmallCNN();self.assertEqual(sum(p.numel() for p in m.parameters()),206922)
        self.assertEqual(macs(m),1218048);self.assertEqual(tuple(m(torch.zeros(3,1,28,28)).shape),(3,10))
    def test_structured_dependencies(self):
        for r,shape in [(.25,(12,24,96)),(.5,(8,16,64))]:
            m,_=structured(SmallCNN(),r)
            self.assertEqual((m.conv1.out_channels,m.conv2.out_channels,m.fc1.out_features),shape)
            self.assertEqual(m.fc1.in_features,49*shape[1]);self.assertEqual(m.fc2.in_features,shape[2])
    def test_masked_export_preserves_experiment_name(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tests') as td:
            root=Path(td);(root/'configs').mkdir()
            shutil.copy2(ROOT/'configs/experiment.json',root/'configs/experiment.json')
            with patch('src.training.ROOT',root):
                save_float(unstructured(SmallCNN(),.5),'U50-before',1)
            self.assertTrue((root/'artifacts/1/U50-before.pt').is_file())
            self.assertTrue((root/'runs/U50-before/1/metrics.json').is_file())
            self.assertFalse((root/'artifacts/1/fc2..pt').exists())
    def test_mask_survives_update(self):
        m=unstructured(SmallCNN(),.8);o=torch.optim.Adam(m.parameters())
        for _ in range(2):
            o.zero_grad();m(torch.randn(4,1,28,28)).sum().backward();o.step()
        m(torch.randn(1,1,28,28))
        for l in m.modules():
            if hasattr(l,'weight_mask'):self.assertTrue(torch.all(l.weight[l.weight_mask==0]==0))
if __name__=='__main__':unittest.main()
