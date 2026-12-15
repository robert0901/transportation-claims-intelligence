import unittest
import pandas as pd
from src.generate_claims import generate, ROOT
from src.pipeline import validate, injury_signal, baseline, THRESHOLD

class TestClaims(unittest.TestCase):
    def test_generator(self):
        df=generate(1000); validate(df); self.assertEqual(len(df),1000)
    def test_injury(self):
        self.assertEqual(injury_signal('No injuries reported.'),'negative_mention')
        self.assertEqual(injury_signal('Driver reported neck pain.'),'mentioned')
        self.assertEqual(injury_signal('Details pending.'),'unknown')
    def test_baseline(self):
        self.assertEqual(baseline('Truck overturned.'),'rollover')
        self.assertEqual(baseline('Details pending.'),'unknown')
    def test_outputs(self):
        raw=pd.read_csv(ROOT/'data/claims_raw.csv'); out=pd.read_csv(ROOT/'data/claims_enriched.csv'); validate(raw)
        self.assertEqual(set(out.claim_id),set(raw.loc[raw.split=='scoring','claim_id']))
        self.assertTrue(out.loc[out.model_score<THRESHOLD,'reported_category'].eq('unclassified').all())
        self.assertTrue(out.loc[out.model_score>=THRESHOLD,'reported_category'].eq(out.loc[out.model_score>=THRESHOLD,'predicted_accident_type']).all())
        self.assertAlmostEqual(out.incurred_loss.sum(),raw.loc[raw.split=='scoring','incurred_loss'].sum(),places=2)
        self.assertTrue(out.loc[out.injury_signal.isin(['mentioned','unknown']),'review_priority'].eq('human_review').all())
if __name__=='__main__': unittest.main()
