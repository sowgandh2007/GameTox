import unittest
import numpy as np
from src.train import load_data
from src.features import normalize
from src.predict import MODES,load_model,classify
class PipelineTests(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize(' N.0.0.B '),'noob')
        self.assertEqual(normalize('noooob'),'noob')
        self.assertEqual(normalize('gg 123'),'gg 123')
    def test_splits(self):
        data=load_data();train=set(data['train'].message)
        self.assertEqual(len(train),1448)
        for k,v in data.items():
            if k!='train':self.assertFalse(train&set(v.message))
    def test_models(self):
        for mode in MODES:
            with self.subTest(mode=mode):
                model=load_model(mode);r,t=classify(model,['gg well played','y0u are a n00b'])
                self.assertEqual(len(r),2);self.assertTrue(r['class'].isin([0,1,2]).all());self.assertTrue(np.allclose(r[['p0','p1','p2']].sum(axis=1),1));self.assertTrue(np.array_equal(r['class'],model.predict(['gg well played','y0u are a n00b'])))
                self.assertGreaterEqual(t,0)
    def test_blank(self):
        with self.assertRaises(ValueError):classify(None,[' '])
if __name__=='__main__':unittest.main()
