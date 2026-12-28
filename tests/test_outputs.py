import json
import unittest
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
class OutputTests(unittest.TestCase):
    def test_provenance(self):
        s=json.loads((ROOT/"results/run_summary.json").read_text())
        self.assertEqual(s["rows"],30000)
        self.assertEqual(s["defaults"],6636)
        self.assertEqual(s["features_used"],19)
        self.assertEqual(s["train"]+s["validation"]+s["test"],30000)
        self.assertEqual(len(s["data_sha256"]),64)
    def test_metrics(self):
        rows=pd.read_csv(ROOT/"results/test_metrics.csv")
        self.assertEqual(len(rows),6)
        for _,r in rows.iterrows():
            self.assertEqual(r.tn+r.fp+r.fn+r.tp,6000)
            self.assertEqual(r.illustrative_cost,r.fp+5*r.fn)
            self.assertAlmostEqual(r.accuracy,(r.tn+r.tp)/6000)
            self.assertAlmostEqual(r.recall,r.tp/(r.tp+r.fn))
            self.assertTrue(0<=r.roc_auc<=1 and 0<=r.average_precision<=1)
    def test_selection(self):
        s=json.loads((ROOT/"results/run_summary.json").read_text())
        v=pd.read_csv(ROOT/"results/validation_metrics.csv",index_col=0)
        self.assertEqual(s["selected_model"],v.loc[["Logistic regression","Random forest"],"average_precision"].idxmax())
        c=pd.read_csv(ROOT/"results/validation_thresholds.csv")
        c=c[c.model==s["selected_model"]]
        self.assertAlmostEqual(s["selected_threshold"],c[c.cost==c.cost.min()].threshold.max())
    def test_notebook(self):
        nb=json.loads((ROOT/"Credit_Default_Prediction.ipynb").read_text())
        codes=[c for c in nb["cells"] if c["cell_type"]=="code" and c["execution_count"]]
        self.assertEqual(len(codes),7)
        for cell in codes:
            compile("".join(cell["source"]),"notebook","exec")
            self.assertFalse(any(out["output_type"]=="error" for out in cell["outputs"]))
if __name__=="__main__": unittest.main()
