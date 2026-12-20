import unittest
import pandas as pd
from image_split import separate

class SplitTests(unittest.TestCase):
    def setUp(self):
        self.frame=pd.DataFrame([dict(image_path=str(i),patient_id=str(i//2),label=str(i%2)) for i in range(60)])
    def test_split(self):
        splits=separate(self.frame)
        groups=[set(self.frame.iloc[x].patient_id) for x in splits]
        self.assertEqual(sum(map(len,groups)),30)
        self.assertEqual(len(set.union(*groups)),30)
        self.assertEqual(sorted(i for s in splits for i in s),list(range(60)))
        for x,y in zip(splits,separate(self.frame)):
            self.assertEqual(list(x),list(y))
    def test_missing(self):
        self.frame.loc[1,'patient_id']=' '
        with self.assertRaises(ValueError): separate(self.frame)
    def test_rare_class(self):
        self.frame.loc[1,'label']='rare'
        with self.assertRaises(ValueError): separate(self.frame)
