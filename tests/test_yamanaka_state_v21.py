import csv
import tempfile
import unittest
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import yamanaka_state_v21 as v
import yamanaka_state_v2 as base
import yamanaka_temporal as temporal


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.input=self.root/"toy.csv"
        base.fixture(self.input)
        self.features=self.root/"features.txt"
        self.features.write_text("gene:signal2\ngene:signal1\n")

    def tearDown(self):
        self.tmp.cleanup()

    def test_harmonize_order_and_duplicate_rejection(self):
        path=self.root/"joined.csv"
        manifest=v.harmonize([self.input],self.features,path)
        genes,*_=base.strict_table(path)
        self.assertEqual(genes,["gene:signal2","gene:signal1"])
        self.assertEqual(manifest["rows"],270)
        self.assertEqual(manifest["output_sha256"],base.digest(path))
        with self.assertRaises(ValueError):
            v.harmonize([self.input,self.input],self.features,self.root/"bad.csv")
        self.features.write_text("gene:signal1\ngene:missing\n")
        with self.assertRaises(ValueError):
            v.harmonize([self.input],self.features,self.root/"missing.csv")

    def test_methylation_contract(self):
        f=self.root/"beta.csv"
        self.features.write_text("gene:cg000001\ngene:cg000002\n")
        with f.open("w",newline="") as handle:
            w=csv.writer(handle)
            w.writerow([*base.META,"gene:cg000001","gene:cg000002"])
            w.writerow(["a","s",40,"neuron",.1,.8])
        self.assertEqual(v.harmonize([f],self.features,self.root/"beta_out.csv",
                                     "methylation")["modality"],"methylation")
        with f.open("a",newline="") as handle:
            csv.writer(handle).writerow(["b","s",60,"neuron",1.2,.8])
        with self.assertRaises(ValueError):
            v.harmonize([f],self.features,self.root/"bad_beta.csv","methylation")

    def test_reference_benchmark(self):
        r=v.reference_benchmark(self.input,None,synthetic=True)
        self.assertTrue(r["synthetic"])
        self.assertEqual(r["reference"]["geo"],"GSE291605")
        self.assertEqual(len(r["cell_types"]),3)
        for row in r["cell_types"].values():
            self.assertFalse(row["mlp_eligible"])
            models=row["models"]
            self.assertLess(models["elasticnet_reference_style"]["outer_test"]["mae_years"],
                            models["median"]["outer_test"]["mae_years"])

    def test_neural_fit(self):
        rng=np.random.default_rng(12)
        X=rng.normal(size=(150,3))
        y=50+10*X[:,0]+rng.normal(size=150)
        with threadpool_limits(limits=1):
            m=base.fit_checked(v.neural(),X[:120],y[:120])
            pred=base.finite_prediction(m,X[120:])
        self.assertLess(np.abs(pred-y[120:]).mean(),
                        np.abs(np.median(y[:120])-y[120:]).mean())

    def test_observed_temporal_forecast(self):
        f=self.root/"long.csv"
        with f.open("w",newline="") as handle:
            w=csv.writer(handle)
            w.writerow(["donor_id","time","value"])
            for i in range(50):
                for t in range(4):
                    w.writerow([str(i),t,i+2*t])
        r=temporal.forecast(f,synthetic=True)
        self.assertLess(r["donor_macro_mae"],r["persistence_baseline_mae"])
        self.assertEqual(r["training_donors"]+r["test_donors"],50)
        with self.assertRaises(ValueError):
            temporal.forecast(f)
        with f.open("a",newline="") as handle:
            csv.writer(handle).writerow(["0",0,10])
        with self.assertRaises(ValueError):
            temporal.forecast(f,synthetic=True)

    def test_evidence_graph(self):
        run=self.root/"run"
        base.run(self.input,run,synthetic=True,permutations=0)
        graph=v.evidence_graph(run/"report.json")
        self.assertTrue(graph["synthetic"])
        self.assertTrue(graph["edges"])
        ids={n["id"] for n in graph["nodes"]}
        for edge in graph["edges"]:
            self.assertIn(edge["source"],ids)
            self.assertIn(edge["target"],ids)
            self.assertFalse(edge["directed"])


if __name__=="__main__":
    unittest.main()
