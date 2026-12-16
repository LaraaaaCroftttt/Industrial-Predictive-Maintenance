"""Run after generating the sample data and training the models."""
import unittest
import numpy as np
import pandas as pd
from train_models import ROOT, OUT, FEATURES, TARGET, read_inputs, split_history

class PipelineTests(unittest.TestCase):
    def test_dataset_shape(self):
        h,c=read_inputs()
        self.assertEqual(len(h),3840)
        self.assertEqual(h.machine_id.nunique(),16)
        self.assertEqual(len(c),16)
        self.assertNotIn(TARGET,c)
    def test_temporal_separation(self):
        h,c=read_inputs()
        a,b,d=split_history(h)
        self.assertLess(a.snapshot_date.max(),b.snapshot_date.min())
        self.assertLess(b.snapshot_date.max(),d.snapshot_date.min())
        self.assertLess(d.snapshot_date.max(),c.snapshot_date.min())
        self.assertEqual((len(a),len(b),len(d)),(2304,768,768))
    def test_features_no_identifiers_or_outcomes(self):
        self.assertFalse({"machine_id","snapshot_date",TARGET}.intersection(FEATURES))
    def test_metrics_and_predictions(self):
        m=pd.read_csv(OUT/"model_metrics.csv")
        p=pd.read_csv(OUT/"test_predictions.csv")
        self.assertEqual(len(m),2)
        self.assertEqual(m.selected.sum(),1)
        self.assertEqual(len(p),768)
        for r in m.itertuples():
            self.assertEqual(r.true_negatives+r.false_positives+r.false_negatives+r.true_positives,768)
            self.assertEqual(r.true_positives+r.false_negatives,r.test_failures)
        s=m[m.selected==1].iloc[0]
        self.assertEqual(int(p.predicted_flag.sum()),s.true_positives+s.false_positives)
        self.assertEqual(int(p[TARGET].sum()),s.test_failures)
        self.assertTrue(p.risk_score.between(0,1).all())
        self.assertEqual(s.validation_average_precision,m.validation_average_precision.max())
    def test_current_screening(self):
        x=pd.read_csv(OUT/"machine_risk.csv")
        self.assertEqual(len(x),16)
        self.assertEqual(x.machine_id.nunique(),16)
        self.assertNotIn(TARGET,x)
        self.assertTrue(x.risk_score.between(0,1).all())
        np.testing.assert_array_equal(x.review_flag,(x.risk_score>=x.review_threshold).astype(int))

if __name__=="__main__":
    unittest.main()
