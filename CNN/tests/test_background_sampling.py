import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from common import validate_config
from train import make_loader
from torch.utils.data import Dataset,WeightedRandomSampler,SequentialSampler

class FixtureDataset(Dataset):
    annotations=[[],[(0,.5,.5,.2,.2)],[(1,.5,.5,.2,.2)]]
    def __len__(self):return 3
    def __getitem__(self,index):return index

class BackgroundSamplingTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((Path(__file__).resolve().parents[1]/'configs/integration_bg8.json').read_text())
    def test_only_training_oversamples_background_and_validation_stays_sequential(self):
        loader=make_loader(FixtureDataset(),self.config,train=True)
        self.assertIsInstance(loader.sampler,WeightedRandomSampler)
        self.assertEqual(loader.sampler.weights.tolist(),[8,1,1])
        self.assertIsInstance(make_loader(FixtureDataset(),self.config).sampler,SequentialSampler)
    def test_invalid_sampling_factors_are_rejected(self):
        for value in (True,0,17,float('nan')):
            with self.subTest(value=value),self.assertRaises(ValueError):validate_config(dict(self.config,background_sampling_multiplier=value))

if __name__=='__main__':unittest.main()
